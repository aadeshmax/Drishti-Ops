"""Drishti-Ops FastAPI application, security middleware, and Cloud Run SPA host."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, JsonValue
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.agent_warroom import run_agent_dispatch  # noqa: E402
from modules.spatial_router import run_spatial_analysis  # noqa: E402
from modules.vision_georef import export_detections_csv, run_vision_georef  # noqa: E402
from schemas import (  # noqa: E402
    DetectionRecord,
    DispatchResponse,
    MissionRunAllResponse,
    SpatialResponse,
    VisionResponse,
)

logger = logging.getLogger("drishti_ops")

DATA_DIR = (BASE_DIR / "data").resolve()
FRONTEND_DIST_DIR = (BASE_DIR.parent / "frontend" / "dist").resolve()

load_dotenv(BASE_DIR / ".env")

AllowedSurge = Literal["moderate", "peak"]

DEFAULT_MC_SAMPLES = 50
MIN_MC_SAMPLES = 10
MAX_MC_SAMPLES = 500
MODERATE_SURGE_M = 1.2
PEAK_SURGE_M = 2.4
MAX_SURGE_M = 5.0
MIN_DEPTH_SCALE = 0.25
SURGE_AREA_EXPONENT = 0.8

DMSP_METADATA: dict[str, str] = {
    "dmsp_mission_id": "ISRO-DMSP-CHN-2026-01",
    "dmsp_sector": "Velachery-Adyar, Chennai",
    "navic_constellation": "IRNSS L5/S-band (14 Sats)",
    "sar_sensor": "Sentinel-1 C-band IW GRD",
}

_ALLOWED_DATA_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".webm", ".jpg", ".jpeg", ".png", ".json", ".geojson", ".csv"}
)
_BLOCKED_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".pyc", ".pyo", ".pyd", ".env", ".toml", ".ini", ".cfg", ".sh", ".bat", ".sqlite", ".db"}
)
_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
}


class DispatchRunPayload(BaseModel):
    """Strict input contract for optional explicit vision + spatial war-room payloads."""

    model_config = ConfigDict(extra="forbid")

    vision: VisionResponse | None = None
    spatial: SpatialResponse | None = None


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(
    title="Drishti-Ops API",
    description="ISRO DMSP Agentic AI Disaster Assessment & Emergency Response Backend",
    version="1.0.0",
    debug=False,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

DATA_DIR.mkdir(parents=True, exist_ok=True)

if (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")),
        name="frontend-assets",
    )

_MISSION_CACHE: dict[str, VisionResponse | SpatialResponse | DispatchResponse | None] = {
    "vision": None,
    "spatial": None,
    "dispatch": None,
}


def _contains_traversal_or_dotfile(raw_target: str) -> bool:
    """Return True if a raw or URL-encoded path attempts directory traversal or dotfile access."""
    decoded_once = urllib.parse.unquote(raw_target)
    decoded_twice = urllib.parse.unquote(decoded_once)
    for candidate in (raw_target, decoded_once, decoded_twice):
        if "\x00" in candidate or "\\" in candidate:
            return True
        path_only = candidate.split("?", 1)[0]
        segments = [seg for seg in path_only.split("/") if seg]
        for seg in segments:
            if seg in (".", "..") or ".." in seg or seg.startswith("."):
                return True
    return False


class SecurityAndTraversalMiddleware:
    """Pure ASGI middleware enforcing raw-URI traversal blocking and security response headers."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap downstream ASGI application."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_path_bytes: bytes = scope.get("raw_path") or b""
        path_str: str = scope.get("path") or ""
        raw_path = raw_path_bytes.decode("latin-1", errors="ignore") or path_str

        if _contains_traversal_or_dotfile(raw_path) or _contains_traversal_or_dotfile(path_str):
            response = JSONResponse(
                status_code=403,
                content={"detail": "Access denied: path traversal or hidden file access is forbidden."},
                headers=_SECURITY_HEADERS,
            )
            await response(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers", []))
                existing = {k.lower() for k, _ in raw_headers}
                for key, val in _SECURITY_HEADERS.items():
                    if key.lower().encode("latin-1") not in existing:
                        raw_headers.append((key.encode("latin-1"), val.encode("latin-1")))
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


app.add_middleware(SecurityAndTraversalMiddleware)


@app.exception_handler(StarletteHTTPException)
async def sanitized_http_exception_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Return sanitized JSON HTTP error payloads without internal stack details."""
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": detail},
        headers=_SECURITY_HEADERS,
    )


@app.exception_handler(RequestValidationError)
async def sanitized_validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return structured 422 validation errors with sanitized field metadata."""
    clean_errors = [
        {
            "loc": [str(part) for part in err.get("loc", ())],
            "msg": str(err.get("msg", "Invalid input.")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": clean_errors},
        headers=_SECURITY_HEADERS,
    )


@app.exception_handler(Exception)
async def sanitized_unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Log unexpected server errors internally and return a safe 500 JSON message."""
    logger.error("Unhandled error on %s: %s", request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error during mission processing."},
        headers=_SECURITY_HEADERS,
    )


def _serve_safe_data_file(file_path: str) -> FileResponse:
    """Validate and serve generated media/mission artifacts strictly from within DATA_DIR."""
    cleaned = file_path.strip().lstrip("/")
    if not cleaned or _contains_traversal_or_dotfile(cleaned):
        raise HTTPException(status_code=403, detail="Forbidden file path.")

    candidate = (DATA_DIR / cleaned).resolve()
    if not candidate.is_relative_to(DATA_DIR):
        raise HTTPException(status_code=403, detail="Forbidden path outside data directory.")

    if candidate.is_symlink():
        raise HTTPException(status_code=403, detail="Symlink access is forbidden.")

    suffix = candidate.suffix.lower()
    if suffix not in _ALLOWED_DATA_EXTENSIONS:
        raise HTTPException(status_code=403, detail="File type is not permitted.")

    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Requested data file not found.")

    return FileResponse(path=str(candidate))


def _apply_surge_scaling(
    spatial: SpatialResponse,
    surge: AllowedSurge,
    surge_m: float | None,
) -> SpatialResponse:
    """Optionally scale SAR flood area/depth metadata for surge queries while preserving base cache."""
    if surge == "moderate" and surge_m is None:
        return spatial

    effective_surge_m = (
        surge_m
        if surge_m is not None
        else (PEAK_SURGE_M if surge == "peak" else MODERATE_SURGE_M)
    )
    depth_scale = max(MIN_DEPTH_SCALE, effective_surge_m / MODERATE_SURGE_M)
    area_scale = round(depth_scale ** SURGE_AREA_EXPONENT, 3)

    scaled_features: list[JsonValue] = []
    raw_features = spatial.sar_flood_geojson.get("features", [])
    if isinstance(raw_features, list):
        for feat in raw_features:
            if not isinstance(feat, dict):
                continue
            raw_props = feat.get("properties")
            props: dict[str, JsonValue] = dict(raw_props) if isinstance(raw_props, dict) else {}
            if isinstance(props.get("area_km2"), (int, float)):
                props["area_km2"] = round(float(props["area_km2"]) * area_scale, 3)  # type: ignore[arg-type]
            if isinstance(props.get("water_depth_est_m"), (int, float)):
                props["water_depth_est_m"] = round(
                    float(props["water_depth_est_m"]) * depth_scale, 2  # type: ignore[arg-type]
                )
            scaled_features.append({**feat, "properties": props})

    return spatial.model_copy(
        update={
            "sar_flood_geojson": {
                "type": "FeatureCollection",
                "features": scaled_features,
            }
        }
    )


@app.get("/api/health")
async def health() -> dict[str, str]:
    """Liveness and readiness probe with ISRO DMSP & NavIC telemetry metadata."""
    return {
        "status": "ok",
        "service": "drishti-ops",
        **DMSP_METADATA,
    }


@app.get("/data/{file_path:path}", include_in_schema=False)
async def serve_data_artifact(file_path: str) -> FileResponse:
    """Serve allowed mission data/media files with strict path-traversal protection."""
    return _serve_safe_data_file(file_path)


@app.get("/media/{file_path:path}", include_in_schema=False)
async def serve_media_artifact(file_path: str) -> FileResponse:
    """Serve annotated UAV WebM/MP4 streams and JPEG keyframes with path-traversal protection."""
    return _serve_safe_data_file(file_path)


@app.post("/api/vision/run", response_model=VisionResponse)
async def vision_run(
    sample_count: int = Query(
        default=DEFAULT_MC_SAMPLES,
        ge=MIN_MC_SAMPLES,
        le=MAX_MC_SAMPLES,
        description="Monte Carlo georeferencing sample count (10-500)",
    ),
) -> VisionResponse:
    """Execute UAV pinhole georeferencing, Monte Carlo accuracy validation, and Gemini verification."""
    vision = run_vision_georef(sample_count=sample_count)
    if sample_count == DEFAULT_MC_SAMPLES:
        _MISSION_CACHE["vision"] = vision
    return vision


@app.get("/api/vision/export/geojson")
async def vision_export_geojson(
    min_confidence: float = Query(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold [0.0, 1.0]",
    ),
    zone_id: str | None = Query(
        default=None,
        pattern=r"^Z[1-9][0-9]?$",
        max_length=4,
        description="Optional zone filter (e.g. Z1)",
    ),
) -> Response:
    """Export georeferenced UAV detections as a RFC 7946 GeoJSON FeatureCollection."""
    cached_vision = _MISSION_CACHE.get("vision")
    vision: VisionResponse = (
        cached_vision if isinstance(cached_vision, VisionResponse) else run_vision_georef()
    )
    _MISSION_CACHE["vision"] = vision

    raw_features = vision.geojson.get("features", [])
    features: list[JsonValue] = []
    if isinstance(raw_features, list):
        for feat in raw_features:
            if not isinstance(feat, dict):
                continue
            props = feat.get("properties")
            if not isinstance(props, dict):
                continue
            conf_raw = props.get("confidence", 0.0)
            conf = float(conf_raw) if isinstance(conf_raw, (int, float)) else 0.0
            if conf >= min_confidence and (zone_id is None or props.get("zone_id") == zone_id):
                features.append(feat)
    payload = json.dumps({"type": "FeatureCollection", "features": features}, indent=2)
    return Response(
        content=payload,
        media_type="application/geo+json",
        headers={"Content-Disposition": 'attachment; filename="drishti_detections.geojson"'},
    )


@app.get("/api/vision/export/csv")
async def vision_export_csv(
    min_confidence: float = Query(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold [0.0, 1.0]",
    ),
    zone_id: str | None = Query(
        default=None,
        pattern=r"^Z[1-9][0-9]?$",
        max_length=4,
        description="Optional zone filter (e.g. Z1)",
    ),
) -> Response:
    """Export georeferenced UAV detections as a tabular CSV report."""
    if min_confidence == 0.0 and zone_id is None:
        csv_text = export_detections_csv()
    else:
        cached_vision = _MISSION_CACHE.get("vision")
        vision: VisionResponse = (
            cached_vision if isinstance(cached_vision, VisionResponse) else run_vision_georef()
        )
        _MISSION_CACHE["vision"] = vision
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["id", "timestamp", "object_class", "confidence", "lat", "lon", "severity", "zone_id", "bbox"]
        )
        for det in vision.detections:
            if det.confidence >= min_confidence and (zone_id is None or det.zone_id == zone_id):
                writer.writerow(
                    [
                        det.id,
                        det.timestamp,
                        det.object_class,
                        f"{det.confidence:.2f}",
                        f"{det.lat:.6f}",
                        f"{det.lon:.6f}",
                        det.severity,
                        det.zone_id,
                        json.dumps(det.bbox),
                    ]
                )
        csv_text = buf.getvalue()

    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="drishti_detections.csv"'},
    )


@app.post("/api/spatial/run", response_model=SpatialResponse)
async def spatial_run(
    detections: list[DetectionRecord] | None = Body(default=None, max_length=MAX_MC_SAMPLES),
    surge: AllowedSurge = Query(
        default="moderate",
        description="Flood surge preset: moderate (+1.2m) or peak (+2.4m)",
    ),
    surge_m: float | None = Query(
        default=None,
        ge=0.0,
        le=MAX_SURGE_M,
        description="Optional flood surge override in meters [0.0, 5.0]",
    ),
) -> SpatialResponse:
    """Run Sentinel-1 SAR Otsu change detection, Shapely road severing, and A* routing."""
    if detections is None:
        cached_vision = _MISSION_CACHE.get("vision")
        vision: VisionResponse = (
            cached_vision if isinstance(cached_vision, VisionResponse) else run_vision_georef()
        )
        _MISSION_CACHE["vision"] = vision
        detections = vision.detections

    base_spatial = run_spatial_analysis(detections)
    _MISSION_CACHE["spatial"] = base_spatial
    return _apply_surge_scaling(base_spatial, surge=surge, surge_m=surge_m)


@app.post("/api/dispatch/run", response_model=DispatchResponse)
async def dispatch_run(
    payload: DispatchRunPayload | None = Body(default=None),
) -> DispatchResponse:
    """Run the 3-agent LangGraph War Room for conflict-free depot triage and NavIC dispatch."""
    if payload is not None and payload.vision is not None and payload.spatial is not None:
        vision = payload.vision
        spatial = payload.spatial
    else:
        cached_vision = _MISSION_CACHE.get("vision")
        vision = (
            payload.vision
            if (payload is not None and payload.vision is not None)
            else (
                cached_vision
                if isinstance(cached_vision, VisionResponse)
                else run_vision_georef()
            )
        )
        cached_spatial = _MISSION_CACHE.get("spatial")
        spatial = (
            payload.spatial
            if (payload is not None and payload.spatial is not None)
            else (
                cached_spatial
                if isinstance(cached_spatial, SpatialResponse)
                else run_spatial_analysis(vision.detections)
            )
        )
    dispatch = run_agent_dispatch(vision, spatial)
    _MISSION_CACHE["dispatch"] = dispatch
    return dispatch


class MissionAssessResponse(MissionRunAllResponse):
    """Full mission assessment response enriched with ISRO DMSP / NavIC / SAR metadata."""

    dmsp_mission_id: str
    dmsp_sector: str
    navic_constellation: str
    sar_sensor: str


def _execute_mission_pipeline(surge: AllowedSurge) -> MissionRunAllResponse:
    """Execute end-to-end Vision -> Spatial -> War Room pipeline synchronously."""
    vision = run_vision_georef()
    base_spatial = run_spatial_analysis(vision.detections)
    spatial = _apply_surge_scaling(base_spatial, surge=surge, surge_m=None)
    dispatch = run_agent_dispatch(vision, spatial)
    _MISSION_CACHE["vision"] = vision
    _MISSION_CACHE["spatial"] = base_spatial
    _MISSION_CACHE["dispatch"] = dispatch
    return MissionRunAllResponse(vision=vision, spatial=spatial, dispatch=dispatch)


@app.post("/api/mission/assess", response_model=MissionAssessResponse)
async def mission_assess(
    surge: AllowedSurge = Query(
        default="moderate",
        description="Flood surge preset: moderate (+1.2m) or peak (+2.4m)",
    ),
) -> MissionAssessResponse:
    """Execute end-to-end Vision -> Spatial -> War Room pipeline with DMSP domain metadata."""
    result = _execute_mission_pipeline(surge=surge)
    return MissionAssessResponse(
        vision=result.vision,
        spatial=result.spatial,
        dispatch=result.dispatch,
        **DMSP_METADATA,
    )


@app.post("/api/mission/run-all", response_model=MissionRunAllResponse)
async def mission_run_all(
    surge: AllowedSurge = Query(
        default="moderate",
        description="Flood surge preset: moderate (+1.2m) or peak (+2.4m)",
    ),
) -> MissionRunAllResponse:
    """Execute end-to-end Vision -> Spatial -> LangGraph War Room pipeline."""
    return _execute_mission_pipeline(surge=surge)


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa_or_static(full_path: str) -> Response:
    """Serve built frontend static files and fall back to index.html for client-side SPA routes."""
    normalized = full_path.strip("/")

    if normalized == "api" or normalized.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    if normalized == "data" or normalized.startswith("data/"):
        raise HTTPException(status_code=404, detail="Data file not found.")
    if normalized == "media" or normalized.startswith("media/"):
        raise HTTPException(status_code=404, detail="Media file not found.")

    if normalized and _contains_traversal_or_dotfile(normalized):
        raise HTTPException(status_code=403, detail="Forbidden path.")

    ext = Path(normalized).suffix.lower() if normalized else ""
    if ext in _BLOCKED_SOURCE_EXTENSIONS:
        raise HTTPException(status_code=403, detail="Forbidden resource type.")

    index_file = FRONTEND_DIST_DIR / "index.html"
    if not index_file.is_file():
        if not normalized:
            return JSONResponse(
                content={"status": "ok", "service": "drishti-ops", "frontend": "build_not_found"}
            )
        raise HTTPException(status_code=404, detail="Resource not found.")

    if normalized:
        candidate = (FRONTEND_DIST_DIR / normalized).resolve()
        if not candidate.is_relative_to(FRONTEND_DIST_DIR):
            raise HTTPException(status_code=403, detail="Forbidden path.")
        if candidate.is_file() and not candidate.is_symlink():
            return FileResponse(path=str(candidate))
        if ext:
            raise HTTPException(status_code=404, detail="Static asset not found.")

    return FileResponse(path=str(index_file))
