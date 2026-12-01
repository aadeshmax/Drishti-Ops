from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class CameraIntrinsics(BaseModel):
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


class UAVTelemetry(BaseModel):
    frame_id: int
    timestamp: str
    lat: float
    lon: float
    alt_agl: float
    roll: float
    pitch: float
    yaw: float


class DetectionRecord(BaseModel):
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
    bbox: list[float]
    lat: float
    lon: float
    severity: Literal["low", "medium", "high", "critical"]
    zone_id: str


class GeorefMetrics(BaseModel):
    mean_error_m: float
    rmse_m: float
    max_error_m: float
    within_10m_pct: float
    target_m: float
    sample_count: int


class VisualDamageReport(BaseModel):
    flood_severity: str
    structural_damage_summary: str
    visible_hazards: list[str]
    provider: str


class VisionResponse(BaseModel):
    video_url: str
    edge_runtime: str
    avg_fps: float
    detections: list[DetectionRecord]
    geojson: dict[str, Any]
    georef_metrics: GeorefMetrics
    visual_damage_report: VisualDamageReport


class SpatialResponse(BaseModel):
    sar_flood_geojson: dict[str, Any]
    blocked_roads_geojson: dict[str, Any]
    safe_routes_geojson: dict[str, Any]
    facilities: list[dict[str, Any]]
    blocked_road_pct: float
    affected_zones: list[dict[str, Any]]


class AgentStep(BaseModel):
    agent_name: str
    role: str
    reasoning: str
    output_summary: str


class DispatchOrder(BaseModel):
    zone_id: str
    zone_name: str
    priority_score: float
    score_breakdown: dict[str, Any]
    recommended_units: list[str]
    assigned_depot: str
    route_eta_min: float | None
    access_mode: str
    rationale: str


class DispatchResponse(BaseModel):
    agent_trace: list[AgentStep]
    dispatch_orders: list[DispatchOrder]
    executive_brief: str
    used_llm: bool
    llm_model: str


class MissionRunAllResponse(BaseModel):
    vision: VisionResponse
    spatial: SpatialResponse
    dispatch: DispatchResponse
