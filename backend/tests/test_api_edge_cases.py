"""Edge-case API validation, security header, CORS, and mock-LLM fallback tests."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from backend.tests.conftest import NativeASGIClient
from modules.agent_warroom import run_agent_dispatch
from modules.vision_georef import _run_gemini_damage_verification
from schemas import DispatchResponse, SpatialResponse, VisionResponse


def test_invalid_coordinates_and_malformed_payloads_return_422(
    api_client: NativeASGIClient,
) -> None:
    """Verify 422 Unprocessable Entity on out-of-bounds WGS-84 coordinates and invalid payloads."""
    out_of_bounds_detection = [
        {
            "id": "DET-BAD-1",
            "timestamp": "2026-12-01T04:15:00Z",
            "object_class": "person",
            "confidence": 0.92,
            "bbox": [100.0, 120.0, 140.0, 180.0],
            "lat": 135.0,  # Invalid latitude > 90.0
            "lon": 80.22,
            "severity": "critical",
            "zone_id": "Z1",
        }
    ]
    resp_lat = api_client.post("/api/spatial/run", json_body=out_of_bounds_detection)
    assert resp_lat.status_code == 422

    malformed_bbox_detection = [
        {
            "id": "DET-BAD-2",
            "timestamp": "2026-12-01T04:15:00Z",
            "object_class": "road_blocked",
            "confidence": 0.85,
            "bbox": [10.0, 20.0],  # Invalid bbox length != 4
            "lat": 12.98,
            "lon": 80.22,
            "severity": "high",
            "zone_id": "Z2",
        }
    ]
    resp_bbox = api_client.post("/api/spatial/run", json_body=malformed_bbox_detection)
    assert resp_bbox.status_code == 422

    extra_field_dispatch = {"unexpected_field": "forbidden"}
    resp_extra = api_client.post("/api/dispatch/run", json_body=extra_field_dispatch)
    assert resp_extra.status_code == 422


def test_query_parameter_bounds_validation(api_client: NativeASGIClient) -> None:
    """Verify strict 422 rejection on invalid surge, sample_count, confidence, and zone_id."""
    assert api_client.post("/api/spatial/run?surge=tsunami").status_code == 422
    assert api_client.post("/api/spatial/run?surge_m=-1.5").status_code == 422
    assert api_client.post("/api/spatial/run?surge_m=12.0").status_code == 422
    assert api_client.post("/api/vision/run?sample_count=2").status_code == 422
    assert api_client.post("/api/vision/run?sample_count=5000").status_code == 422
    assert api_client.get("/api/vision/export/geojson?min_confidence=1.5").status_code == 422
    assert api_client.get("/api/vision/export/csv?zone_id=INVALID_SQL").status_code == 422


def test_path_traversal_dotfile_and_unknown_routes(api_client: NativeASGIClient) -> None:
    """Verify 403 blocking on path traversal / dotfiles and 404 on unknown API routes."""
    assert api_client.get("/data/..%2Fmain.py").status_code == 403
    assert api_client.get("/data/%2e%2e%2fschemas.py").status_code == 403
    assert api_client.get("/media/.env").status_code == 403
    assert api_client.get("/.env").status_code == 403
    assert api_client.get("/main.py").status_code == 403
    assert api_client.get("/api/nonexistent-endpoint").status_code == 404


def test_security_headers_and_cors_preflight(api_client: NativeASGIClient) -> None:
    """Verify hardened security headers and CORS preflight responses."""
    health_resp = api_client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.headers.get("x-content-type-options") == "nosniff"
    assert health_resp.headers.get("x-frame-options") == "DENY"
    assert health_resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"

    preflight_resp = api_client.options(
        "/api/mission/assess",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight_resp.status_code == 200
    assert preflight_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_mock_failing_gemini_and_groq_graceful_fallback(
    monkeypatch: pytest.MonkeyPatch,
    pipeline_outputs: tuple[VisionResponse, SpatialResponse, DispatchResponse],
    tmp_path: Path,
) -> None:
    """Verify pipeline falls back deterministically when Gemini or Groq SDKs raise runtime errors."""
    vision, spatial, _ = pipeline_outputs

    dummy_keyframe = tmp_path / "keyframe.jpg"
    dummy_keyframe.write_bytes(b"\xff\xd8\xff\xe0dummy_jpeg")

    monkeypatch.setenv("GEMINI_API_KEY", "test-simulated-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-simulated-key")

    class _FailingModels:
        def generate_content(self, **_kwargs: object) -> object:
            raise RuntimeError("Simulated Gemini API 503 outage")

    class _FailingGenAIClient:
        def __init__(self, **_kwargs: object) -> None:
            self.models = _FailingModels()

    fake_genai_mod = types.ModuleType("google.genai")
    fake_types_mod = types.ModuleType("google.genai.types")
    setattr(fake_genai_mod, "Client", _FailingGenAIClient)
    setattr(fake_genai_mod, "types", fake_types_mod)
    setattr(
        fake_types_mod,
        "Part",
        type("Part", (), {"from_bytes": staticmethod(lambda **_kw: None)}),
    )
    setattr(
        fake_types_mod,
        "GenerateContentConfig",
        lambda **_kw: None,
    )
    fake_google_pkg = types.ModuleType("google")
    setattr(fake_google_pkg, "genai", fake_genai_mod)

    monkeypatch.setitem(sys.modules, "google", fake_google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)

    fallback_report = _run_gemini_damage_verification(dummy_keyframe, vision.detections)
    assert fallback_report.provider == "deterministic-fallback"
    assert len(fallback_report.visible_hazards) >= 3

    class _FailingChatGroq:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def invoke(self, _messages: object) -> object:
            raise RuntimeError("Simulated Groq API rate-limit error")

    fake_groq_mod = types.ModuleType("langchain_groq")
    setattr(fake_groq_mod, "ChatGroq", _FailingChatGroq)
    monkeypatch.setitem(sys.modules, "langchain_groq", fake_groq_mod)

    dispatch_fallback = run_agent_dispatch(vision, spatial)
    assert dispatch_fallback.used_llm is False
    assert dispatch_fallback.llm_model == "deterministic-fallback"
    assert len(dispatch_fallback.dispatch_orders) == 4
    assert dispatch_fallback.dispatch_orders[0].zone_id == "Z3"
