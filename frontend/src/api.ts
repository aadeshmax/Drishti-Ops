import type {
  DetectionRecord,
  DispatchResponse,
  HealthResponse,
  MissionRunAllResponse,
  SpatialResponse,
  VisionResponse,
} from "./types";

const rawBaseUrl =
  (import.meta as ImportMeta & { env?: Record<string, string | undefined> }).env
    ?.VITE_API_BASE_URL ?? "";

/**
 * Relative empty string ("") by default so single-container Cloud Run (`*.run.app`),
 * Docker localhost (`:8080`), and Vite dev proxy (`:5173`) work seamlessly without CORS drift.
 */
export const API_BASE_URL: string = rawBaseUrl.trim().replace(/\/+$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw new Error(`API ${path} failed (${response.status}): ${detail}`);
  }
  return response.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function runVisionAssessment(): Promise<VisionResponse> {
  return requestJson<VisionResponse>("/api/vision/run", { method: "POST" });
}

export function runSpatialAnalysis(
  detections?: DetectionRecord[]
): Promise<SpatialResponse> {
  return requestJson<SpatialResponse>("/api/spatial/run", {
    method: "POST",
    body: detections ? JSON.stringify(detections) : undefined,
  });
}

export function runDispatchWarRoom(
  vision?: VisionResponse,
  spatial?: SpatialResponse
): Promise<DispatchResponse> {
  return requestJson<DispatchResponse>("/api/dispatch/run", {
    method: "POST",
    body: vision && spatial ? JSON.stringify({ vision, spatial }) : undefined,
  });
}

export function runMissionAssessment(): Promise<MissionRunAllResponse> {
  return requestJson<MissionRunAllResponse>("/api/mission/run-all", {
    method: "POST",
  });
}

export function getGeoJsonExportUrl(): string {
  return `${API_BASE_URL}/api/vision/export/geojson`;
}

export function getCsvExportUrl(): string {
  return `${API_BASE_URL}/api/vision/export/csv`;
}

export function resolveMediaUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${normalizedPath}`;
}
