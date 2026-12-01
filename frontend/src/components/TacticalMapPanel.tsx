import { ExternalLink, Navigation, Waves } from "lucide-react";
import { useEffect, useState } from "react";
import {
  CircleMarker,
  MapContainer,
  Polygon,
  Polyline,
  Popup,
  TileLayer,
} from "react-leaflet";
import type { DetectionSeverity, SpatialResponse, VisionResponse } from "../types";

interface TacticalMapPanelProps {
  vision: VisionResponse | null;
  spatial: SpatialResponse | null;
  loading: boolean;
}

interface SarFeature {
  geometry?: { coordinates?: number[][][] };
  properties?: {
    id?: string;
    name?: string;
    zone_id?: string;
    area_km2?: number;
    backscatter_drop_db?: number;
    otsu_threshold?: number;
    water_depth_est_m?: number;
    centroid_lat?: number;
    centroid_lon?: number;
  };
}

interface BlockedRoadFeature {
  geometry?: { coordinates?: number[][] };
  properties?: {
    edge_id?: string;
    name?: string;
    blocked_by?: string[];
    block_reason?: string;
    length_m?: number;
  };
}

interface SafeRouteFeature {
  geometry?: { coordinates?: number[][] };
  properties?: {
    zone_id?: string;
    zone_name?: string;
    depot_id?: string;
    depot_name?: string;
    distance_m?: number;
    eta_min?: number;
    is_critical_evac?: boolean;
  };
}

interface FacilityItem {
  id: string;
  name: string;
  type?: string;
  category?: string;
  lat: number;
  lon: number;
  capacity?: number;
  units?: Record<string, number>;
}

interface AffectedZoneItem {
  zone_id: string;
  zone_name: string;
  accessible?: boolean;
  road_accessible?: boolean;
  access_mode?: string;
  assigned_depot?: string;
  route_eta_min?: number | null;
}

type LayerKey = "sar" | "blocked" | "routes" | "facilities" | "detections";
type SurgeScenario = "moderate" | "peak";

const SURGE_CONFIG: Record<
  SurgeScenario,
  {
    label: string;
    radiusScale: number;
    areaScale: number;
    depthFactor: number;
    fillOpacity: number;
  }
> = {
  moderate: {
    label: "+1.2m Moderate Surge",
    radiusScale: 0.82,
    areaScale: 0.67,
    depthFactor: 0.7,
    fillOpacity: 0.2,
  },
  peak: {
    label: "+2.4m Cyclone Michaung Peak",
    radiusScale: 1.32,
    areaScale: 1.74,
    depthFactor: 1.35,
    fillOpacity: 0.34,
  },
};

function scalePolygonRing(
  ring: number[][],
  scale: number,
  centroidLat?: number,
  centroidLon?: number
): [number, number][] {
  if (!ring.length) return [];
  let cLon = centroidLon;
  let cLat = centroidLat;
  if (cLon === undefined || cLat === undefined) {
    const sum = ring.reduce(
      (acc, [lon, lat]) => [acc[0] + lon, acc[1] + lat],
      [0, 0]
    );
    cLon = sum[0] / ring.length;
    cLat = sum[1] / ring.length;
  }
  return ring.map(([lon, lat]) => [
    cLat! + (lat - cLat!) * scale,
    cLon! + (lon - cLon!) * scale,
  ]);
}

const CHENNAI_CENTER: [number, number] = [12.9815, 80.218];

const OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";

const LAYER_TOGGLES: Array<{ key: LayerKey; label: string }> = [
  { key: "sar", label: "SAR Flood" },
  { key: "blocked", label: "Blocked Roads" },
  { key: "routes", label: "Safe Routes" },
  { key: "facilities", label: "Facilities" },
  { key: "detections", label: "Detections" },
];

function getSeverityColor(severity: DetectionSeverity): string {
  switch (severity) {
    case "critical":
      return "#EF4444";
    case "high":
      return "#F97316";
    case "medium":
      return "#06B6D4";
    case "low":
      return "#10B981";
  }
}

function getFacilityColor(category?: string): string {
  if (category === "depot") return "#0071E3";
  if (category === "hospital") return "#10B981";
  return "#6E6E80";
}

export default function TacticalMapPanel({
  vision,
  spatial,
  loading,
}: TacticalMapPanelProps) {
  const [isDark, setIsDark] = useState<boolean>(() =>
    typeof document !== "undefined"
      ? document.documentElement.classList.contains("dark")
      : true
  );

  const [surge, setSurge] = useState<SurgeScenario>("moderate");
  const [matrixExpanded, setMatrixExpanded] = useState<boolean>(true);

  const [layers, setLayers] = useState<Record<LayerKey, boolean>>({
    sar: true,
    blocked: true,
    routes: true,
    facilities: true,
    detections: true,
  });

  const surgeSpec = SURGE_CONFIG[surge];
  const isPeakSurge = surge === "peak";

  useEffect(() => {
    const root = document.documentElement;
    const syncTheme = () => setIsDark(root.classList.contains("dark"));
    syncTheme();

    const observer = new MutationObserver(syncTheme);
    observer.observe(root, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);

  const toggleLayer = (key: LayerKey) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const sarFeatures =
    (spatial?.sar_flood_geojson?.features as SarFeature[] | undefined) ?? [];
  const blockedFeatures =
    (spatial?.blocked_roads_geojson?.features as BlockedRoadFeature[] | undefined) ??
    [];
  const safeRouteFeatures =
    (spatial?.safe_routes_geojson?.features as SafeRouteFeature[] | undefined) ??
    [];
  const facilities = (spatial?.facilities as FacilityItem[] | undefined) ?? [];
  const affectedZones =
    (spatial?.affected_zones as AffectedZoneItem[] | undefined) ?? [];

  return (
    <section
      aria-labelledby="spatial-panel-heading"
      className="map-panel-reveal flex flex-col gap-4 rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] p-5 dark:border-white/[0.08] dark:bg-[#2F2F2F]"
    >
      <style>{`html.dark .leaflet-tile-pane { filter: brightness(0.65) invert(1) contrast(2.2) hue-rotate(190deg) saturate(0.35); }`}</style>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <Navigation aria-hidden="true" className="h-4 w-4 text-[#6E6E80] dark:text-[#9B9B9F]" />
          <h2
            id="spatial-panel-heading"
            className="text-sm font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]"
          >
            SAR Flood &amp; Tactical Routing
          </h2>
        </div>
        <span className="font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
          12.9815°N, 80.2180°E
        </span>
      </div>

      {/* Interactive Flood Surge Scenario Pill Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] px-3 py-2 dark:border-white/[0.08] dark:bg-[#171717]">
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#6E6E80] dark:text-[#9B9B9F]">
          <Waves aria-hidden="true" className="h-3.5 w-3.5" />
          <span>Flood Surge</span>
        </div>
        <div
          role="group"
          aria-label="Flood surge simulator"
          className="inline-flex items-center gap-1 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] p-0.5 dark:border-white/[0.08] dark:bg-[#2F2F2F]"
        >
          {(["moderate", "peak"] as const).map((key) => {
            const active = surge === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => setSurge(key)}
                aria-pressed={active}
                aria-label={`Select ${SURGE_CONFIG[key].label} scenario`}
                className={`rounded-full px-2.5 py-1 font-mono text-[10px] font-medium transition-all duration-200 ease-out active:scale-[0.98] ${
                  active
                    ? "bg-[#0071E3] text-[#FFFFFF]"
                    : "text-[#6E6E80] hover:text-[#0D0D0D] dark:text-[#9B9B9F] dark:hover:text-[#ECECEC]"
                }`}
              >
                {SURGE_CONFIG[key].label}
              </button>
            );
          })}
        </div>
      </div>

      <nav aria-label="Map overlay layer controls" className="flex flex-wrap items-center gap-1.5">
        {LAYER_TOGGLES.map(({ key, label }) => {
          const active = layers[key];
          return (
            <button
              key={key}
              type="button"
              onClick={() => toggleLayer(key)}
              aria-pressed={active}
              aria-label={`Toggle ${label} map layer`}
              className={`rounded-full border px-3 py-1 text-[11px] font-medium transition-all duration-200 ease-out focus:outline-none focus:ring-2 focus:ring-[#0071E3] active:scale-[0.98] ${
                active
                  ? "border-[#0071E3] bg-[#0071E3] text-[#FFFFFF]"
                  : "border-[#E5E7EB] bg-[#F9F9FB] text-[#6E6E80] hover:text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#171717] dark:text-[#9B9B9F] dark:hover:text-[#ECECEC]"
              }`}
            >
              {label}
            </button>
          );
        })}
      </nav>

      <div
        role="region"
        aria-label="Interactive Sentinel-1 SAR flood and A* detour map"
        className="relative h-[380px] w-full overflow-hidden rounded-xl border border-[#E5E7EB] bg-[#F9F9FB] dark:border-white/[0.08] dark:bg-[#171717]"
      >
        <MapContainer
          center={CHENNAI_CENTER}
          zoom={14}
          scrollWheelZoom={true}
          className="h-full w-full"
        >
          <TileLayer
            url={OSM_TILE_URL}
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            maxZoom={19}
          />

          {layers.sar &&
            sarFeatures.map((feat, idx) => {
              const ring = feat.geometry?.coordinates?.[0] ?? [];
              const props = feat.properties;
              const latLngs = scalePolygonRing(
                ring,
                surgeSpec.radiusScale,
                props?.centroid_lat,
                props?.centroid_lon
              );
              const scaledArea =
                props?.area_km2 !== undefined
                  ? props.area_km2 * surgeSpec.areaScale
                  : undefined;
              const scaledDepth =
                props?.water_depth_est_m !== undefined
                  ? props.water_depth_est_m * surgeSpec.depthFactor
                  : undefined;
              return (
                <Polygon
                  key={`${props?.id ?? `sar-${idx}`}-${surge}`}
                  positions={latLngs}
                  pathOptions={{
                    color: isPeakSurge ? "#0891B2" : "#06B6D4",
                    fillColor: "#06B6D4",
                    fillOpacity: surgeSpec.fillOpacity,
                    weight: isPeakSurge ? 2.2 : 1.5,
                  }}
                >
                  <Popup>
                    <div className="space-y-1 text-xs leading-relaxed text-[#0D0D0D]">
                      <div className="font-semibold">
                        {props?.name ?? "SAR Flood Zone"}
                      </div>
                      <div className="font-mono text-[11px] text-[#6E6E80]">
                        {props?.id ?? "SAR"} · Zone {props?.zone_id ?? "—"} ·{" "}
                        {surgeSpec.label}
                      </div>
                      <div className="font-mono text-[11px]">
                        Simulated Area:{" "}
                        {scaledArea !== undefined
                          ? `${scaledArea.toFixed(3)} km²`
                          : "—"}
                      </div>
                      <div className="font-mono text-[11px]">
                        Backscatter drop:{" "}
                        {props?.backscatter_drop_db !== undefined
                          ? `${props.backscatter_drop_db.toFixed(2)} dB`
                          : "—"}
                      </div>
                      <div className="font-mono text-[11px]">
                        Otsu threshold:{" "}
                        {props?.otsu_threshold !== undefined
                          ? `${props.otsu_threshold.toFixed(2)} dB`
                          : "—"}
                      </div>
                      <div className="font-mono text-[11px]">
                        Est. depth:{" "}
                        {scaledDepth !== undefined
                          ? `${scaledDepth.toFixed(1)} m`
                          : "—"}
                      </div>
                    </div>
                  </Popup>
                </Polygon>
              );
            })}

          {layers.blocked &&
            blockedFeatures.map((feat, idx) => {
              const coords = feat.geometry?.coordinates ?? [];
              const latLngs = coords.map(
                ([lon, lat]) => [lat, lon] as [number, number]
              );
              const props = feat.properties;
              return (
                <Polyline
                  key={props?.edge_id ?? `blk-${idx}`}
                  positions={latLngs}
                  pathOptions={{
                    color: "#EF4444",
                    weight: 3.5,
                    dashArray: "6 5",
                    opacity: 0.9,
                    className: "blocked-route-flow",
                  }}
                >
                  <Popup>
                    <div className="space-y-1 text-xs leading-relaxed text-[#0D0D0D]">
                      <div className="font-semibold">
                        {props?.name ?? "Severed Road"}
                      </div>
                      <div className="font-mono text-[11px] text-[#6E6E80]">
                        Edge {props?.edge_id ?? "—"} · {props?.length_m ?? "—"} m
                      </div>
                      <div className="font-mono text-[11px]">
                        Blocked by:{" "}
                        {props?.blocked_by?.length
                          ? props.blocked_by.join(", ")
                          : "Flood / Debris"}
                      </div>
                    </div>
                  </Popup>
                </Polyline>
              );
            })}

          {layers.routes &&
            safeRouteFeatures.map((feat, idx) => {
              const coords = feat.geometry?.coordinates ?? [];
              const latLngs = coords.map(
                ([lon, lat]) => [lat, lon] as [number, number]
              );
              const props = feat.properties;
              const highlightEvac = isPeakSurge && (props?.is_critical_evac ?? true);
              return (
                <Polyline
                  key={`${props?.zone_id ?? `rte-${idx}`}-${surge}`}
                  positions={latLngs}
                  pathOptions={{
                    color: highlightEvac ? "#0071E3" : "#10B981",
                    weight: highlightEvac ? 5.5 : 4,
                    opacity: highlightEvac ? 0.98 : 0.92,
                    dashArray: "10 8",
                    className: "safe-route-flow",
                  }}
                >
                  <Popup>
                    <div className="space-y-1 text-xs leading-relaxed text-[#0D0D0D]">
                      <div className="font-semibold">
                        {highlightEvac ? "Critical Evac Corridor → " : "Safe Detour → "}
                        {props?.zone_name ?? props?.zone_id}
                      </div>
                      <div className="font-mono text-[11px]">
                        Depot: {props?.depot_name ?? props?.depot_id ?? "—"}
                      </div>
                      <div className="font-mono text-[11px]">
                        ETA:{" "}
                        {props?.eta_min !== undefined
                          ? `${props.eta_min.toFixed(1)} min`
                          : "—"}
                        {props?.distance_m !== undefined
                          ? ` · ${props.distance_m} m`
                          : ""}
                      </div>
                    </div>
                  </Popup>
                </Polyline>
              );
            })}

          {layers.facilities &&
            facilities.map((fac) => {
              const category = fac.category ?? fac.type ?? "facility";
              const color = getFacilityColor(category);
              return (
                <CircleMarker
                  key={fac.id}
                  center={[fac.lat, fac.lon]}
                  radius={7}
                  pathOptions={{
                    color: isDark ? "#ECECEC" : "#FFFFFF",
                    fillColor: color,
                    fillOpacity: 0.92,
                    weight: 2,
                  }}
                >
                  <Popup>
                    <div className="space-y-1 text-xs leading-relaxed text-[#0D0D0D]">
                      <div className="font-semibold">{fac.name}</div>
                      <div className="font-mono text-[11px] uppercase text-[#6E6E80]">
                        {fac.id} · {category}
                      </div>
                      {fac.capacity !== undefined && (
                        <div className="font-mono text-[11px]">
                          Capacity: {fac.capacity} beds/slots
                        </div>
                      )}
                      {fac.units && (
                        <div className="font-mono text-[11px]">
                          Boats: {fac.units.rescue_boats ?? 0} · Amb:{" "}
                          {fac.units.ambulances ?? 0} · NDRF:{" "}
                          {fac.units.ndrf_squads ?? 0}
                        </div>
                      )}
                      <div className="font-mono text-[11px] text-[#6E6E80]">
                        {fac.lat.toFixed(5)}, {fac.lon.toFixed(5)}
                      </div>
                    </div>
                  </Popup>
                </CircleMarker>
              );
            })}

          {layers.detections &&
            vision?.detections.map((det) => {
              const pinColor = getSeverityColor(det.severity);
              const mapsUrl = `https://www.google.com/maps/@?api=1&map_action=map&center=${det.lat},${det.lon}&zoom=18&basemap=satellite`;
              return (
                <CircleMarker
                  key={det.id}
                  center={[det.lat, det.lon]}
                  radius={5.5}
                  pathOptions={{
                    color: isDark ? "#171717" : "#FFFFFF",
                    fillColor: pinColor,
                    fillOpacity: 0.92,
                    weight: 1.5,
                  }}
                >
                  <Popup>
                    <div className="min-w-[205px] space-y-1.5 text-xs leading-relaxed text-[#0D0D0D]">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold">{det.object_class}</span>
                        <span className="font-mono text-[10px] uppercase text-[#6E6E80]">
                          {det.severity}
                        </span>
                      </div>
                      <div className="font-mono text-[11px] text-[#6E6E80]">
                        {det.id} · Zone {det.zone_id} ·{" "}
                        {Math.round(det.confidence * 100)}%
                      </div>
                      <div className="font-mono text-[11px]">
                        Time: {det.timestamp}
                      </div>
                      <div className="font-mono text-[11px]">
                        BBox: [{det.bbox.map((v) => Math.round(v)).join(", ")}]
                      </div>
                      <div className="font-mono text-[11px]">
                        Coords: {det.lat.toFixed(5)}, {det.lon.toFixed(5)}
                      </div>
                      <div className="pt-1">
                        <a
                          href={mapsUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1.5 rounded-full border border-[#0071E3] px-2.5 py-1 text-[11px] font-medium text-[#0071E3] transition-all duration-200 hover:bg-[#0071E3]/10 active:scale-[0.98]"
                        >
                          <span>Inspect in Google Maps Satellite</span>
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      </div>
                    </div>
                  </Popup>
                </CircleMarker>
              );
            })}
        </MapContainer>
      </div>

      {affectedZones.length > 0 && (
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#6E6E80] dark:text-[#9B9B9F]">
              Sector Access Matrix
            </span>
            <button
              type="button"
              onClick={() => setMatrixExpanded((prev) => !prev)}
              aria-expanded={matrixExpanded}
              aria-controls="sector-access-matrix"
              aria-label={
                matrixExpanded ? "Collapse sector access matrix" : "Expand sector access matrix"
              }
              className="rounded-full border border-[#E5E7EB] bg-[#F9F9FB] px-2.5 py-0.5 font-mono text-[10px] font-medium text-[#6E6E80] transition-all duration-200 hover:text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#171717] dark:text-[#9B9B9F] dark:hover:text-[#ECECEC]"
            >
              {matrixExpanded ? "Hide" : "Show"}
            </button>
          </div>
          {matrixExpanded && (
            <div id="sector-access-matrix" className="grid grid-cols-2 gap-2">
              {affectedZones.map((zone) => {
                const roadOk = zone.road_accessible ?? zone.accessible ?? false;
                return (
                  <div
                    key={zone.zone_id}
                    className="flex items-center justify-between rounded-xl border border-[#E5E7EB] bg-[#F9F9FB] px-3 py-2 text-xs dark:border-white/[0.08] dark:bg-[#171717]"
                  >
                    <div className="flex items-center gap-2 truncate">
                      <span
                        aria-hidden="true"
                        className={`h-2 w-2 shrink-0 rounded-full ${
                          roadOk ? "bg-emerald-500" : "bg-red-500"
                        }`}
                      />
                      <span className="truncate font-medium text-[#0D0D0D] dark:text-[#ECECEC]">
                        {zone.zone_id}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
                      {roadOk && zone.route_eta_min !== null && zone.route_eta_min !== undefined
                        ? `${zone.route_eta_min.toFixed(1)}m`
                        : "Boat/Air"}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#6E6E80] dark:text-[#9B9B9F]">
        <div className="flex flex-wrap items-center gap-3.5">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-cyan-500" />
            SAR Flood
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-red-500" />
            Severed
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className={`h-2 w-2 rounded-full ${
                isPeakSurge ? "bg-[#0071E3]" : "bg-emerald-500"
              }`}
            />
            {isPeakSurge ? "Critical Evac" : "Safe Route"}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#0071E3]" />
            Depot
          </span>
        </div>
        <span aria-live="polite" className="font-mono text-[11px]">
          {spatial
            ? `${spatial.affected_zones.length} zones · ${spatial.blocked_road_pct.toFixed(1)}% blocked`
            : loading
              ? "Computing A* routes..."
              : "Awaiting spatial run"}
        </span>
      </div>
    </section>
  );
}
