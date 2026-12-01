from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterator

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure both repo root (for `from backend.main import app`) and backend/ (for internal imports) are on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
for path_str in (str(REPO_ROOT), str(BACKEND_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from backend.main import app  # noqa: E402
from modules.agent_warroom import (  # noqa: E402
    build_navic_emergency_packet,
    run_agent_dispatch,
)
from modules.spatial_router import run_spatial_analysis  # noqa: E402
from modules.vision_georef import (  # noqa: E402
    _build_intrinsic_matrix,
    _evaluate_monte_carlo_georef,
    _load_seed,
    _project_pixel_to_wgs84,
    run_vision_georef,
)


class _ASGICompatClient:
    """Sync ASGI client fallback when Starlette TestClient hits httpx>=0.28 / anyio3 incompatibilities."""

    def __init__(self, asgi_app: Any) -> None:
        self._app = asgi_app

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            return await ac.request(method, url, **kwargs)

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return asyncio.run(self._request("GET", url, **kwargs))

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return asyncio.run(self._request("POST", url, **kwargs))


def _create_client() -> Any:
    try:
        return TestClient(app)
    except TypeError:
        return _ASGICompatClient(app)


client = _create_client()


@pytest.fixture(scope="module", autouse=True)
def offline_hermetic_env() -> Iterator[None]:
    """Run automated pipeline tests hermetically via deterministic fallbacks without waiting on live LLM APIs."""
    saved = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "GROQ_API_KEY")}
    os.environ["GEMINI_API_KEY"] = ""
    os.environ["GROQ_API_KEY"] = ""
    try:
        yield
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


@pytest.fixture(scope="module")
def pipeline_outputs() -> tuple[Any, Any, Any]:
    vision = run_vision_georef()
    spatial = run_spatial_analysis(vision.detections)
    dispatch = run_agent_dispatch(vision, spatial)
    return vision, spatial, dispatch


def test_health_endpoint() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload.get("status") == "ok"
    assert payload.get("service") == "drishti-ops"


def test_pinhole_georef_and_monte_carlo_accuracy() -> None:
    seed = _load_seed()
    k_mat = _build_intrinsic_matrix(seed["camera_intrinsics"])
    k_inv = np.linalg.inv(k_mat)
    telem_by_frame = {int(t["frame_id"]): t for t in seed["uav_telemetry"]}

    # Direct pinhole ray-ground projection sanity check on first telemetry frame center pixel
    t0 = seed["uav_telemetry"][0]
    proj_lat, proj_lon = _project_pixel_to_wgs84(
        u=float(seed["camera_intrinsics"]["cx"]),
        v=float(seed["camera_intrinsics"]["cy"]),
        k_inv=k_inv,
        uav_lat=float(t0["lat"]),
        uav_lon=float(t0["lon"]),
        alt_agl=float(t0["alt_agl"]),
        roll_deg=float(t0["roll"]),
        pitch_deg=float(t0["pitch"]),
        yaw_deg=float(t0["yaw"]),
    )
    assert abs(proj_lat - float(t0["lat"])) < 0.001
    assert abs(proj_lon - float(t0["lon"])) < 0.001

    # 50-sample Monte Carlo evaluation with NavIC +/-1.5m & gimbal +/-0.5 deg jitter
    metrics = _evaluate_monte_carlo_georef(
        raw_detections=seed["detections"],
        telemetry_by_frame=telem_by_frame,
        k_inv=k_inv,
        sample_count=50,
        target_m=10.0,
    )
    assert metrics.mean_error_m < 10.0
    assert metrics.within_10m_pct == 100.0
    assert metrics.sample_count == 50


def test_spatial_isolation_and_dijkstra_detours(
    pipeline_outputs: tuple[Any, Any, Any],
) -> None:
    _, spatial, _ = pipeline_outputs

    zones_by_id = {z["zone_id"]: z for z in spatial.affected_zones}
    assert set(zones_by_id.keys()) >= {"Z1", "Z2", "Z3", "Z4"}

    # Z3 (Pallikaranai Marsh Edge) must be isolated and marked boat_or_air_only
    z3 = zones_by_id["Z3"]
    assert z3["access_mode"] == "boat_or_air_only"
    assert z3["road_accessible"] is False
    assert z3["route_eta_min"] is None

    # Z1, Z2, Z4 must retain valid Dijkstra detours
    route_zone_ids = {
        feat["properties"]["zone_id"]
        for feat in spatial.safe_routes_geojson["features"]
    }
    for zid in ("Z1", "Z2", "Z4"):
        zone = zones_by_id[zid]
        assert zone["road_accessible"] is True
        assert zone["route_eta_min"] is not None and zone["route_eta_min"] > 0
        assert zid in route_zone_ids


def test_warroom_priority_math_non_conflict_allocation_and_navic_packet(
    pipeline_outputs: tuple[Any, Any, Any],
) -> None:
    seed = _load_seed()
    _, _, dispatch = pipeline_outputs

    assert len(dispatch.dispatch_orders) == 4
    assert len(dispatch.agent_trace) == 3

    # 1. Verify exact 45/30/25 weighted priority formula and descending ranking
    scores = [o.priority_score for o in dispatch.dispatch_orders]
    assert scores == sorted(scores, reverse=True)

    for order in dispatch.dispatch_orders:
        b = order.score_breakdown
        expected = round(
            0.45 * float(b["life_risk"])
            + 0.30 * float(b["structural_damage"])
            + 0.25 * float(b["access_isolation"]),
            1,
        )
        assert order.priority_score == expected

    # 2. Verify zero depot double-booking across D1, D2, D3
    depot_stock: dict[str, dict[str, int]] = {
        d["id"]: {k: int(v) for k, v in d["units"].items()}
        for d in seed["depots"]
    }
    allocated_usage: dict[str, dict[str, int]] = {
        did: {"rescue_boats": 0, "ambulances": 0, "ndrf_squads": 0, "supply_drones": 0}
        for did in depot_stock
    }

    unit_pattern = re.compile(r"^(\d+)x\s+(.+?)\s+\((D\d+)\)$")
    for order in dispatch.dispatch_orders:
        assert len(order.recommended_units) > 0
        for unit_str in order.recommended_units:
            match = unit_pattern.match(unit_str.strip())
            assert match is not None, f"Unexpected unit format: {unit_str}"
            qty = int(match.group(1))
            label = match.group(2).lower()
            depot_id = match.group(3)
            assert depot_id in allocated_usage

            if "boat" in label:
                key = "rescue_boats"
            elif "ambulance" in label:
                key = "ambulances"
            elif "ndrf" in label or "squad" in label:
                key = "ndrf_squads"
            elif "drone" in label:
                key = "supply_drones"
            else:
                raise AssertionError(f"Unrecognized unit label: {label}")

            allocated_usage[depot_id][key] += qty

    for depot_id, stock in depot_stock.items():
        for unit_key, max_qty in stock.items():
            assert allocated_usage[depot_id][unit_key] <= max_qty, (
                f"Depot {depot_id} over-allocated {unit_key}: "
                f"{allocated_usage[depot_id][unit_key]} > {max_qty}"
            )

    # 3. Verify ISRO NavIC (IRNSS) L5/S NMEA-style emergency packet formatting & checksum
    packet = build_navic_emergency_packet(
        zone_id="Z3",
        zone_name="Pallikaranai Marsh Edge",
        lat=12.9740,
        lon=80.2215,
        priority_score=99.8,
        access_mode="boat_air_only",
        assigned_depot="Adyar Coastal Boat Base",
    )
    nmea_regex = re.compile(
        r"^\$IRNSS,DMSP,Z3,PALLIKARANAI,12\.9740N,080\.2215E,PRIO-99\.8,BOAT-AIR,D3-ADYAR\*([0-9A-F]{2})$"
    )
    m = nmea_regex.match(packet)
    assert m is not None, f"Invalid NavIC packet format: {packet}"

    body = packet[1 : packet.index("*")]
    expected_checksum = 0
    for ch in body:
        expected_checksum ^= ord(ch)
    assert m.group(1) == f"{expected_checksum:02X}"


def test_mission_run_all_and_export_endpoints() -> None:
    run_resp = client.post("/api/mission/run-all")
    assert run_resp.status_code == 200
    data = run_resp.json()
    assert "vision" in data and "spatial" in data and "dispatch" in data
    assert data["vision"]["georef_metrics"]["mean_error_m"] < 10.0
    assert data["vision"]["georef_metrics"]["within_10m_pct"] == 100.0

    geojson_resp = client.get("/api/vision/export/geojson")
    assert geojson_resp.status_code == 200
    geojson_data = json.loads(geojson_resp.text)
    assert geojson_data.get("type") == "FeatureCollection"
    assert len(geojson_data.get("features", [])) > 0

    csv_resp = client.get("/api/vision/export/csv")
    assert csv_resp.status_code == 200
    csv_lines = [line for line in csv_resp.text.strip().splitlines() if line.strip()]
    assert len(csv_lines) > 1
    assert "id" in csv_lines[0].lower() and "lat" in csv_lines[0].lower()
