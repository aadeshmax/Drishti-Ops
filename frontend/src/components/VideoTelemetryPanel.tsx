import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import { Compass, Crosshair, Download, Eye, ShieldAlert } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { getCsvExportUrl, getGeoJsonExportUrl, resolveMediaUrl } from "../api";
import type { DetectionSeverity, VisionResponse } from "../types";

gsap.registerPlugin(useGSAP);

interface VideoTelemetryPanelProps {
  vision: VisionResponse | null;
  loading: boolean;
}

const SEVERITY_DOT_CLASS: Record<DetectionSeverity, string> = {
  critical: "bg-red-500",
  high: "bg-amber-500",
  medium: "bg-cyan-500",
  low: "bg-emerald-500",
};

function formatObjectClass(raw: string): string {
  return raw
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export default function VideoTelemetryPanel({ vision, loading }: VideoTelemetryPanelProps) {
  const panelRef = useRef<HTMLElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [videoFailed, setVideoFailed] = useState(false);

  useEffect(() => {
    setVideoFailed(false);
    const el = videoRef.current;
    if (el && vision?.video_url) {
      el.load();
      el.play().catch(() => {
        // Ignore autoplay policy rejection; user still has native controls
      });
    }
  }, [vision?.video_url]);

  useGSAP(
    () => {
      if (!vision) return;
      gsap.from(".vision-card", {
        y: 16,
        opacity: 0,
        duration: 0.5,
        stagger: 0.06,
        ease: "power3.out",
        clearProps: "transform,opacity",
      });
    },
    { scope: panelRef, dependencies: [vision?.video_url, vision?.detections.length] }
  );

  const passedTarget = vision
    ? vision.georef_metrics.mean_error_m < vision.georef_metrics.target_m
    : false;

  return (
    <section
      ref={panelRef}
      aria-labelledby="vision-panel-heading"
      className="dashboard-reveal flex flex-col gap-4 rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] p-5 dark:border-white/[0.08] dark:bg-[#2F2F2F]"
    >
      {/* Header + Edge Runtime / FPS pills */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <Compass aria-hidden="true" className="h-4 w-4 text-[#6E6E80] dark:text-[#9B9B9F]" />
          <h2
            id="vision-panel-heading"
            className="text-sm font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]"
          >
            UAV Vision &amp; Georeferencing
          </h2>
        </div>

        <div aria-live="polite" className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#F9F9FB] px-2.5 py-0.5 font-mono text-[11px] text-[#6E6E80] dark:border-white/[0.08] dark:bg-[#171717] dark:text-[#9B9B9F]">
            <span
              aria-hidden="true"
              className={`h-1.5 w-1.5 rounded-full ${
                vision ? "bg-emerald-500" : "bg-[#9B9B9F]"
              }`}
            />
            {vision ? vision.edge_runtime : "Standby"}
          </span>
          {vision && (
            <span className="inline-flex items-center rounded-full border border-[#E5E7EB] bg-[#F9F9FB] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#171717] dark:text-[#ECECEC]">
              {vision.avg_fps.toFixed(1)} FPS
            </span>
          )}
        </div>
      </div>

      {/* Annotated UAV Video Feed */}
      <div className="relative overflow-hidden rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] dark:border-white/[0.08] dark:bg-[#171717]">
        {vision ? (
          videoFailed ? (
            <img
              src={resolveMediaUrl("/media/annotated_keyframe.jpg")}
              alt="Annotated UAV EO/IR keyframe over Velachery, Chennai"
              className="aspect-video w-full object-cover"
            />
          ) : (
            <video
              ref={videoRef}
              key={vision.video_url}
              poster={resolveMediaUrl("/media/annotated_keyframe.jpg")}
              aria-label="Annotated UAV EO/IR flood surveillance video feed over Velachery, Chennai"
              autoPlay
              loop
              muted
              playsInline
              controls
              preload="auto"
              onError={() => setVideoFailed(true)}
              className="aspect-video w-full bg-[#0D0D0D] object-cover"
            >
              <source
                src={resolveMediaUrl(vision.video_url)}
                type={vision.video_url.endsWith(".webm") ? "video/webm" : "video/mp4"}
              />
            </video>
          )
        ) : (
          <div className="flex aspect-video w-full flex-col items-center justify-center gap-2 px-4 text-center">
            <Crosshair className="h-5 w-5 text-[#6E6E80] dark:text-[#9B9B9F]" />
            <p className="text-xs leading-relaxed text-[#6E6E80] dark:text-[#9B9B9F]">
              {loading
                ? "Running Edge CV, ISRO NavIC (IRNSS) L5/S + Multi-GNSS georeferencing & Gemini vision..."
                : "Run Mission Assessment to process annotated UAV telemetry"}
            </p>
          </div>
        )}

        {/* Scanning Laser Sweep Overlay during active mission assessment */}
        {loading && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 z-10 overflow-hidden"
          >
            <div className="uav-laser-sweep absolute inset-x-0 h-[2px] bg-[#0071E3]" />
            <div className="absolute left-3 top-3 inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF]/90 px-2.5 py-0.5 font-mono text-[10px] font-medium text-[#0D0D0D] backdrop-blur-sm dark:border-white/[0.12] dark:bg-[#171717]/90 dark:text-[#ECECEC]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#0071E3]" />
              NAVIC L5/S TELEMETRY SCAN
            </div>
          </div>
        )}
      </div>

      {vision && (
        <>
          {/* Georeferencing Accuracy Scorecard */}
          <div className="vision-card rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] p-4 dark:border-white/[0.08] dark:bg-[#171717]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Crosshair className="h-3.5 w-3.5 text-[#6E6E80] dark:text-[#9B9B9F]" />
                <h3 className="text-xs font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
                  Georeferencing Accuracy Scorecard
                </h3>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#ECECEC]">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    passedTarget ? "bg-emerald-500" : "bg-red-500"
                  }`}
                />
                {passedTarget
                  ? `PASS (<${vision.georef_metrics.target_m}m)`
                  : `EXCEEDS ${vision.georef_metrics.target_m}m`}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div>
                <p className="text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">Mean Error</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-[#0D0D0D] dark:text-[#ECECEC]">
                  {vision.georef_metrics.mean_error_m.toFixed(2)}m
                </p>
              </div>
              <div>
                <p className="text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">RMSE</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-[#0D0D0D] dark:text-[#ECECEC]">
                  {vision.georef_metrics.rmse_m.toFixed(2)}m
                </p>
              </div>
              <div>
                <p className="text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">Max Error</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-[#0D0D0D] dark:text-[#ECECEC]">
                  {vision.georef_metrics.max_error_m.toFixed(2)}m
                </p>
              </div>
              <div>
                <p className="text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">Within 10m</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-[#0D0D0D] dark:text-[#ECECEC]">
                  {vision.georef_metrics.within_10m_pct.toFixed(1)}%
                </p>
              </div>
            </div>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
              <p className="font-mono text-[10px] text-[#6E6E80] dark:text-[#9B9B9F]">
                Monte Carlo n={vision.georef_metrics.sample_count} · NavIC IRNSS ±1.5m · Gimbal ±0.5°
              </p>
              <span
                title="ISRO NavIC (IRNSS) L5/S + Multi-GNSS"
                className="inline-flex items-center rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2 py-0.5 font-mono text-[10px] text-[#6E6E80] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#9B9B9F]"
              >
                NavIC IRNSS L5/S
              </span>
            </div>
            <p className="mt-1 font-mono text-[10px] text-[#6E6E80] dark:text-[#9B9B9F]">
              Positioning: ISRO NavIC (IRNSS) L5/S + Multi-GNSS
            </p>
          </div>

          {/* Gemini Visual Damage Assessment */}
          <div className="vision-card rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] p-4 dark:border-white/[0.08] dark:bg-[#171717]">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Eye className="h-3.5 w-3.5 text-[#6E6E80] dark:text-[#9B9B9F]" />
                <h3 className="text-xs font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
                  Gemini Visual Damage Assessment
                </h3>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2.5 py-0.5 font-mono text-[11px] text-[#6E6E80] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#9B9B9F]">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    vision.visual_damage_report.provider === "gemini-4-hydrogen"
                      ? "bg-cyan-500"
                      : "bg-[#9B9B9F]"
                  }`}
                />
                {vision.visual_damage_report.provider}
              </span>
            </div>

            <p className="text-xs font-semibold text-[#0D0D0D] dark:text-[#ECECEC]">
              {vision.visual_damage_report.flood_severity}
            </p>
            <p className="mt-1.5 text-xs leading-relaxed text-[#6E6E80] dark:text-[#9B9B9F]">
              {vision.visual_damage_report.structural_damage_summary}
            </p>

            {vision.visual_damage_report.visible_hazards.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-1.5">
                {vision.visual_damage_report.visible_hazards.map((hazard, idx) => (
                  <span
                    key={`${hazard}-${idx}`}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2.5 py-1 text-[11px] text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#ECECEC]"
                  >
                    <ShieldAlert className="h-3 w-3 shrink-0 text-[#6E6E80] dark:text-[#9B9B9F]" />
                    <span>{hazard}</span>
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Export Actions */}
          <div className="vision-card flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
              {vision.detections.length} Georeferenced Detections
            </span>
            <div className="flex items-center gap-2">
              <a
                href={getGeoJsonExportUrl()}
                download="drishti_detections.geojson"
                aria-label="Export georeferenced UAV detections as GeoJSON"
                className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3.5 py-1.5 text-xs font-medium text-[#0D0D0D] transition-all duration-200 ease-out hover:bg-[#F9F9FB] active:scale-[0.98] dark:border-white/[0.12] dark:bg-[#171717] dark:text-[#ECECEC] dark:hover:bg-[#212121]"
              >
                <Download aria-hidden="true" className="h-3.5 w-3.5" />
                Export GeoJSON
              </a>
              <a
                href={getCsvExportUrl()}
                download="drishti_detections.csv"
                aria-label="Export georeferenced UAV detections as CSV"
                className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3.5 py-1.5 text-xs font-medium text-[#0D0D0D] transition-all duration-200 ease-out hover:bg-[#F9F9FB] active:scale-[0.98] dark:border-white/[0.12] dark:bg-[#171717] dark:text-[#ECECEC] dark:hover:bg-[#212121]"
              >
                <Download aria-hidden="true" className="h-3.5 w-3.5" />
                Export CSV
              </a>
            </div>
          </div>

          {/* Scrollable Georeferenced Detection Feed */}
          <div
            role="region"
            aria-label="Georeferenced UAV detections feed"
            tabIndex={0}
            className="vision-card rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] dark:border-white/[0.08] dark:bg-[#171717]"
          >
            <div className="max-h-60 divide-y divide-[#E5E7EB] overflow-y-auto dark:divide-white/[0.06]">
              {vision.detections.map((det) => (
                <div
                  key={det.id}
                  className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-xs"
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${SEVERITY_DOT_CLASS[det.severity]}`}
                      title={`Severity: ${det.severity}`}
                    />
                    <div className="min-w-0">
                      <p className="truncate font-medium text-[#0D0D0D] dark:text-[#ECECEC]">
                        {formatObjectClass(det.object_class)}
                      </p>
                      <p className="font-mono text-[10px] text-[#6E6E80] dark:text-[#9B9B9F]">
                        {det.id} · {det.zone_id} · {(det.confidence * 100).toFixed(0)}%
                      </p>
                    </div>
                  </div>
                  <div className="shrink-0 text-right font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
                    <div>{det.lat.toFixed(5)}°N</div>
                    <div>{det.lon.toFixed(5)}°E</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
