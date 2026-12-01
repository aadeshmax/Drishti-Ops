"""Core unit and end-to-end pipeline verification tests for Drishti-Ops."""

from __future__ import annotations

import json
import re

import numpy as np

from backend.tests.conftest import NativeASGIClient
from modules.agent_warroom import build_navic_emergency_packet
from modules.vision_georef import (
    _build_intrinsic_matrix,
    _evaluate_monte_carlo_georef,
    _load_seed,
    _project_pixel_to_wgs84,
)
from schemas import DispatchResponse, SpatialResponse, VisionResponse

CHENNAI_LAT_MIN = 12.85
CHENNAI_LAT_MAX = 13.15
CHENNAI_LON_MIN = 80.15
CHENNAI_LON_MAX = 80.32


def test_health_and_dmsp_metadata_endpoint(api_client: NativeASGIClient) -> None:
    """Verify GET /api/health returns 200 OK with ISRO DMSP / NavIC / SAR metadata."""
    response = api_client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload.get("status") == "ok"
    assert payload.get("service") == "drishti-ops"
    assert payload.get("dmsp_mission_id") == "ISRO-DMSP-CHN-2026-01"
    assert payload.get("dmsp_sector") == "Velachery-Adyar, Chennai"
    assert "IRNSS" in str(payload.get("navic_constellation", ""))
    assert "Sentinel-1" in str(payload.get("sar_sensor", ""))


def test_pinhole_georef_chennai_bounds_and_monte_carlo_accuracy(
    pipeline_outputs: tuple[VisionResponse, SpatialResponse, DispatchResponse],
) -> None:
    """Verify pinhole ray-ground projection, Chennai bounds, and <10m CEP Monte Carlo accuracy."""
    vision, _, _ = pipeline_outputs
    seed = _load_seed()
    intrinsics = seed["camera_intrinsics"]
    assert isinstance(intrinsics, dict)
    k_mat = _build_intrinsic_matrix(intrinsics)
    k_inv = np.linalg.inv(k_mat)

    telemetry_list = seed["uav_telemetry"]
    raw_detections = seed["detections"]
    assert isinstance(telemetry_list, list) and isinstance(raw_detections, list)
    telem_by_frame = {
        int(t["frame_id"]): t for t in telemetry_list if isinstance(t, dict)  # type: ignore[arg-type]
    }

    t0 = telemetry_list[0]
    assert isinstance(t0, dict)
    proj_lat, proj_lon = _project_pixel_to_wgs84(
        u=float(intrinsics["cx"]),  # type: ignore[arg-type]
        v=float(intrinsics["cy"]),  # type: ignore[arg-type]
        k_inv=k_inv,
        uav_lat=float(t0["lat"]),  # type: ignore[arg-type]
        uav_lon=float(t0["lon"]),  # type: ignore[arg-type]
        alt_agl=float(t0["alt_agl"]),  # type: ignore[arg-type]
        roll_deg=float(t0["roll"]),  # type: ignore[arg-type]
        pitch_deg=float(t0["pitch"]),  # type: ignore[arg-type]
        yaw_deg=float(t0["yaw"]),  # type: ignore[arg-type]
    )
    assert abs(proj_lat - float(t0["lat"])) < 0.001  # type: ignore[arg-type]
    assert abs(proj_lon - float(t0["lon"])) < 0.001  # type: ignore[arg-type]

    for det in vision.detections:
        assert CHENNAI_LAT_MIN <= det.lat <= CHENNAI_LAT_MAX, f"Lat out of Chennai bounds: {det.lat}"
        assert CHENNAI_LON_MIN <= det.lon <= CHENNAI_LON_MAX, f"Lon out of Chennai bounds: {det.lon}"

    metrics = _evaluate_monte_carlo_georef(
        raw_detections=raw_detections,
        telemetry_by_frame=telem_by_frame,
        k_inv=k_inv,
        sample_count=50,
        target_m=10.0,
    )
    assert metrics.mean_error_m < 10.0
    assert metrics.within_10m_pct == 100.0
    assert metrics.sample_count == 50


def test_spatial_isolation_and_astar_detours(
    pipeline_outputs: tuple[VisionResponse, SpatialResponse, DispatchResponse],
) -> None:
    """Verify SAR Otsu road severing isolates Z3 while A* detours reach Z1, Z2, and Z4."""
    _, spatial, _ = pipeline_outputs

    zones_by_id = {str(z["zone_id"]): z for z in spatial.affected_zones}
    assert set(zones_by_id.keys()) >= {"Z1", "Z2", "Z3", "Z4"}

    z3 = zones_by_id["Z3"]
    assert z3["access_mode"] == "boat_or_air_only"
    assert z3["road_accessible"] is False
    assert z3["route_eta_min"] is None

    features = spatial.safe_routes_geojson.get("features", [])
    assert isinstance(features, list)
    route_zone_ids = {
        str(feat["properties"]["zone_id"])  # type: ignore[index]
        for feat in features
        if isinstance(feat, dict) and isinstance(feat.get("properties"), dict)
    }
    for zid in ("Z1", "Z2", "Z4"):
        zone = zones_by_id[zid]
        assert zone["road_accessible"] is True
        eta = zone["route_eta_min"]
        assert isinstance(eta, (int, float)) and eta > 0
        assert zid in route_zone_ids


def test_warroom_priority_math_non_conflict_allocation_and_navic_packet(
    pipeline_outputs: tuple[VisionResponse, SpatialResponse, DispatchResponse],
) -> None:
    """Verify deterministic 45/30/25 triage ordering, conflict-free depots, and NavIC XOR packet."""
    seed = _load_seed()
    _, _, dispatch = pipeline_outputs

    assert len(dispatch.dispatch_orders) == 4
    assert len(dispatch.agent_trace) == 3
    assert dispatch.used_llm is False
    assert dispatch.llm_model == "deterministic-fallback"

    scores = [o.priority_score for o in dispatch.dispatch_orders]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[1] >= scores[2] >= scores[3]

    for order in dispatch.dispatch_orders:
        b = order.score_breakdown
        life_val = float(b["life_risk"])  # type: ignore[arg-type]
        dmg_val = float(b["structural_damage"])  # type: ignore[arg-type]
        iso_val = float(b["access_isolation"])  # type: ignore[arg-type]
        expected = round(0.45 * life_val + 0.30 * dmg_val + 0.25 * iso_val, 1)
        assert order.priority_score == expected

    raw_depots = seed["depots"]
    assert isinstance(raw_depots, list)
    depot_stock: dict[str, dict[str, int]] = {
        str(d["id"]): {
            str(k): int(v)
            for k, v in d["units"].items()  # type: ignore[union-attr]
            if isinstance(v, (int, float))
        }
        for d in raw_depots
        if isinstance(d, dict)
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
            assert allocated_usage[depot_id][unit_key] <= max_qty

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


def test_mission_assess_run_all_and_export_endpoints(api_client: NativeASGIClient) -> None:
    """Verify /api/mission/assess, /api/mission/run-all, Chennai bounds, and GeoJSON/CSV exports."""
    assess_resp = api_client.post("/api/mission/assess?surge=peak")
    assert assess_resp.status_code == 200
    assess_data = assess_resp.json()
    assert assess_data.get("dmsp_mission_id") == "ISRO-DMSP-CHN-2026-01"
    assert "navic_constellation" in assess_data
    assert "sar_sensor" in assess_data

    vision_block = assess_data.get("vision")
    assert isinstance(vision_block, dict)
    dets = vision_block.get("detections")
    assert isinstance(dets, list) and len(dets) > 0
    for det in dets:
        assert isinstance(det, dict)
        lat, lon = float(det["lat"]), float(det["lon"])
        assert CHENNAI_LAT_MIN <= lat <= CHENNAI_LAT_MAX
        assert CHENNAI_LON_MIN <= lon <= CHENNAI_LON_MAX

    dispatch_block = assess_data.get("dispatch")
    assert isinstance(dispatch_block, dict)
    orders = dispatch_block.get("dispatch_orders")
    assert isinstance(orders, list) and len(orders) == 4
    order_scores = [float(o["priority_score"]) for o in orders if isinstance(o, dict)]
    assert order_scores == sorted(order_scores, reverse=True)

    run_resp = api_client.post("/api/mission/run-all")
    assert run_resp.status_code == 200

    geojson_resp = api_client.get("/api/vision/export/geojson?min_confidence=0.8&zone_id=Z3")
    assert geojson_resp.status_code == 200
    geojson_data = json.loads(geojson_resp.text)
    assert geojson_data.get("type") == "FeatureCollection"
    for feat in geojson_data.get("features", []):
        assert feat["properties"]["zone_id"] == "Z3"
        assert feat["properties"]["confidence"] >= 0.8

    csv_resp = api_client.get("/api/vision/export/csv?min_confidence=0.8&zone_id=Z1")
    assert csv_resp.status_code == 200
    csv_lines = [line for line in csv_resp.text.strip().splitlines() if line.strip()]
    assert len(csv_lines) >= 2
    assert "id" in csv_lines[0].lower() and "lat" in csv_lines[0].lower()
