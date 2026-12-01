"""Pydantic v2 data contracts for the Drishti-Ops ISRO DMSP disaster response API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, JsonValue

JsonDict = dict[str, JsonValue]


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsic calibration parameters in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


class UAVTelemetry(BaseModel):
    """Synchronized NavIC IRNSS L5/S + gimbal attitude telemetry for a UAV video frame."""

    frame_id: int
    timestamp: str
    lat: float
    lon: float
    alt_agl: float
    roll: float
    pitch: float
    yaw: float


class DetectionRecord(BaseModel):
    """Georeferenced airborne EO/IR object detection projected onto WGS-84."""

    id: str
    timestamp: str
    object_class: Literal[
        "person",
        "vehicle",
        "building_intact",
        "building_damaged",
        "building_destroyed",
        "road_blocked",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] = Field(min_length=4, max_length=4)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    severity: Literal["low", "medium", "high", "critical"]
    zone_id: str


class GeorefMetrics(BaseModel):
    """Monte Carlo pinhole georeferencing accuracy metrics against mission CEP target."""

    mean_error_m: float
    rmse_m: float
    max_error_m: float
    within_10m_pct: float
    target_m: float
    sample_count: int


class VisualDamageReport(BaseModel):
    """Structured multimodal flood and structural damage assessment for a sector keyframe."""

    flood_severity: str
    structural_damage_summary: str
    visible_hazards: list[str]
    provider: str


class VisionResponse(BaseModel):
    """Complete output of the UAV Vision & NavIC Pinhole Georeferencing pipeline."""

    video_url: str
    edge_runtime: str
    avg_fps: float
    detections: list[DetectionRecord]
    geojson: JsonDict
    georef_metrics: GeorefMetrics
    visual_damage_report: VisualDamageReport


class SpatialResponse(BaseModel):
    """Complete output of Sentinel-1 SAR Otsu flood masking and A* tactical routing."""

    sar_flood_geojson: JsonDict
    blocked_roads_geojson: JsonDict
    safe_routes_geojson: JsonDict
    facilities: list[JsonDict]
    blocked_road_pct: float
    affected_zones: list[JsonDict]


class AgentStep(BaseModel):
    """Single explainable reasoning trace emitted by a LangGraph War Room agent."""

    agent_name: str
    role: str
    reasoning: str
    output_summary: str


class DispatchOrder(BaseModel):
    """Priority-ranked, conflict-free emergency resource dispatch order for a crisis zone."""

    zone_id: str
    zone_name: str
    priority_score: float
    score_breakdown: JsonDict
    recommended_units: list[str]
    assigned_depot: str
    route_eta_min: float | None
    access_mode: str
    rationale: str


class DispatchResponse(BaseModel):
    """Complete output of the 3-agent LangGraph Tactical War Room."""

    agent_trace: list[AgentStep]
    dispatch_orders: list[DispatchOrder]
    executive_brief: str
    used_llm: bool
    llm_model: str


class MissionRunAllResponse(BaseModel):
    """Aggregated response combining Vision, SAR Spatial, and War Room outputs."""

    vision: VisionResponse
    spatial: SpatialResponse
    dispatch: DispatchResponse
