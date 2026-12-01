export type DetectionObjectClass =
  | "person"
  | "vehicle"
  | "building_intact"
  | "building_damaged"
  | "building_destroyed"
  | "road_blocked";

export type DetectionSeverity = "low" | "medium" | "high" | "critical";

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface UAVTelemetry {
  frame_id: number;
  timestamp: string;
  lat: number;
  lon: number;
  alt_agl: number;
  roll: number;
  pitch: number;
  yaw: number;
}

export interface DetectionRecord {
  id: string;
  timestamp: string;
  object_class: DetectionObjectClass;
  confidence: number;
  bbox: number[];
  lat: number;
  lon: number;
  severity: DetectionSeverity;
  zone_id: string;
}

export interface GeorefMetrics {
  mean_error_m: number;
  rmse_m: number;
  max_error_m: number;
  within_10m_pct: number;
  target_m: number;
  sample_count: number;
}

export interface VisualDamageReport {
  flood_severity: string;
  structural_damage_summary: string;
  visible_hazards: string[];
  provider: string;
}

export interface VisionResponse {
  video_url: string;
  edge_runtime: string;
  avg_fps: number;
  detections: DetectionRecord[];
  geojson: Record<string, unknown>;
  georef_metrics: GeorefMetrics;
  visual_damage_report: VisualDamageReport;
}

export interface SpatialResponse {
  sar_flood_geojson: Record<string, unknown>;
  blocked_roads_geojson: Record<string, unknown>;
  safe_routes_geojson: Record<string, unknown>;
  facilities: Record<string, unknown>[];
  blocked_road_pct: number;
  affected_zones: Record<string, unknown>[];
}

export interface AgentStep {
  agent_name: string;
  role: string;
  reasoning: string;
  output_summary: string;
}

export interface DispatchOrder {
  zone_id: string;
  zone_name: string;
  priority_score: number;
  score_breakdown: Record<string, unknown>;
  recommended_units: string[];
  assigned_depot: string;
  route_eta_min: number | null;
  access_mode: string;
  rationale: string;
}

export interface DispatchResponse {
  agent_trace: AgentStep[];
  dispatch_orders: DispatchOrder[];
  executive_brief: string;
  used_llm: boolean;
  llm_model: string;
}

export interface MissionRunAllResponse {
  vision: VisionResponse;
  spatial: SpatialResponse;
  dispatch: DispatchResponse;
}

export interface HealthResponse {
  status: string;
  service: string;
}
