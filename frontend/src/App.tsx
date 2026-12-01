import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import { Moon, Sun } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { runMissionAssessment } from "./api";
import AgentDispatchPanel from "./components/AgentDispatchPanel";
import BootOverlay from "./components/BootOverlay";
import TacticalMapPanel from "./components/TacticalMapPanel";
import VideoTelemetryPanel from "./components/VideoTelemetryPanel";
import type { MissionRunAllResponse } from "./types";

gsap.registerPlugin(useGSAP);

const LOGO_CANDIDATES = [
  "/drishti-logo.png",
  "/drishti-logo.svg",
  "/logo.png",
];

function useAnimatedNumber(target: number | null, durationMs = 800): number | null {
  const [value, setValue] = useState<number | null>(target);

  useEffect(() => {
    if (target === null) {
      setValue(null);
      return;
    }

    let rafId = 0;
    const startTime = performance.now();

    const step = (now: number) => {
      const elapsed = now - startTime;
      const ratio = Math.min(1, elapsed / durationMs);
      const eased = 1 - Math.pow(1 - ratio, 3);
      setValue(target * eased);
      if (ratio < 1) {
        rafId = window.requestAnimationFrame(step);
      } else {
        setValue(target);
      }
    };

    rafId = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(rafId);
  }, [target, durationMs]);

  return value;
}

export default function App() {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    const saved = localStorage.getItem("drishti-theme");
    return saved ? saved === "dark" : true;
  });
  const [bootComplete, setBootComplete] = useState<boolean>(false);
  const [logoIndex, setLogoIndex] = useState<number>(0);
  const [mission, setMission] = useState<MissionRunAllResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const dashboardRef = useRef<HTMLDivElement | null>(null);

  const handleBootComplete = useCallback(() => {
    setBootComplete(true);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
      localStorage.setItem("drishti-theme", "dark");
    } else {
      root.classList.remove("dark");
      localStorage.setItem("drishti-theme", "light");
    }
  }, [darkMode]);

  useGSAP(
    () => {
      if (!bootComplete) return;

      // Stagger-reveal header, 4 KPI cards, and non-map panels (70ms stagger)
      gsap.from(".dashboard-reveal", {
        y: 16,
        opacity: 0,
        duration: 0.5,
        stagger: 0.07,
        ease: "power3.out",
        clearProps: "transform,opacity",
      });

      // Map wrapper receives opacity-only fade (NEVER transform on Leaflet containers)
      gsap.from(".map-panel-reveal", {
        opacity: 0,
        duration: 0.5,
        delay: 0.42,
        ease: "power3.out",
        clearProps: "opacity",
      });
    },
    { scope: dashboardRef, dependencies: [bootComplete] }
  );

  async function handleRunMission() {
    setLoading(true);
    setError(null);
    try {
      const data = await runMissionAssessment();
      setMission(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run mission assessment");
    } finally {
      setLoading(false);
    }
  }

  const vision = mission?.vision ?? null;
  const spatial = mission?.spatial ?? null;
  const dispatch = mission?.dispatch ?? null;

  const animatedFps = useAnimatedNumber(vision ? vision.avg_fps : null, 800);
  const animatedMeanErr = useAnimatedNumber(
    vision ? vision.georef_metrics.mean_error_m : null,
    800
  );
  const animatedDetections = useAnimatedNumber(
    vision ? vision.detections.length : null,
    800
  );
  const animatedBlockedPct = useAnimatedNumber(
    spatial ? spatial.blocked_road_pct : null,
    800
  );

  const hasCustomLogo = logoIndex < LOGO_CANDIDATES.length;

  return (
    <div
      ref={dashboardRef}
      className="min-h-screen bg-[#FFFFFF] text-[#0D0D0D] transition-colors duration-200 dark:bg-[#212121] dark:text-[#ECECEC]"
    >
      {!bootComplete && <BootOverlay onComplete={handleBootComplete} />}

      <header
        role="banner"
        aria-label="ISRO DMSP Mission Command Header"
        className="dashboard-reveal border-b border-[#E5E7EB] bg-[#F9F9FB] dark:border-white/[0.08] dark:bg-[#171717]"
      >
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-full border border-[#E5E7EB] bg-[#FFFFFF] p-0.5 dark:border-white/[0.1] dark:bg-[#2F2F2F]">
              {hasCustomLogo ? (
                <img
                  src={LOGO_CANDIDATES[logoIndex]}
                  alt="Drishti-Ops ISRO DMSP Emblem"
                  onError={() => setLogoIndex((prev) => prev + 1)}
                  className="h-full w-full rounded-full object-contain"
                />
              ) : (
                <svg
                  viewBox="0 0 40 40"
                  className="h-6 w-6 text-[#0D0D0D] dark:text-[#ECECEC]"
                  fill="none"
                  aria-hidden="true"
                >
                  <circle cx="20" cy="20" r="16" stroke="currentColor" strokeWidth="2" />
                  <path
                    d="M8 20C11.5 14.5 15.5 12 20 12C24.5 12 28.5 14.5 32 20C28.5 25.5 24.5 28 20 28C15.5 28 11.5 25.5 8 20Z"
                    stroke="currentColor"
                    strokeWidth="1.8"
                  />
                  <circle cx="20" cy="20" r="3.5" stroke="#0071E3" strokeWidth="2" />
                </svg>
              )}
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
                DRISHTI-OPS // ISRO DMSP AGENTIC COMMAND
              </h1>
              <p className="font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
                VELACHERY–ADYAR SECTOR · CHENNAI FLOOD RESPONSE
              </p>
            </div>
          </div>

          <nav
            aria-label="Primary mission controls and theme switcher"
            className="flex flex-wrap items-center gap-2.5"
          >
            <div className="hidden items-center gap-2 md:flex" aria-label="Subsystem readiness">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-1 text-xs font-medium text-[#6E6E80] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#9B9B9F]">
                <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                Edge CV
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-1 text-xs font-medium text-[#6E6E80] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#9B9B9F]">
                <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-cyan-500" />
                Gemini Vision
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-1 text-xs font-medium text-[#6E6E80] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#9B9B9F]">
                <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                Groq War Room
              </span>
            </div>

            <button
              type="button"
              onClick={handleRunMission}
              disabled={loading}
              aria-busy={loading}
              aria-label={
                loading
                  ? "Assessing Velachery-Adyar flood telemetry, please wait"
                  : "Run full ISRO DMSP mission assessment"
              }
              className="rounded-full bg-[#0D0D0D] px-5 py-2 text-xs font-semibold text-[#FFFFFF] transition-all duration-200 ease-out hover:opacity-90 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-[#FFFFFF] dark:text-[#0D0D0D]"
            >
              {loading ? "Assessing Mission..." : "Run Mission Assessment"}
            </button>

            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-pressed={darkMode}
              aria-label={darkMode ? "Switch to light mode" : "Switch to dark mode"}
              className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-[#E5E7EB] bg-[#FFFFFF] text-[#0D0D0D] transition-all duration-200 ease-out hover:bg-[#F9F9FB] active:scale-[0.98] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#ECECEC] dark:hover:bg-[#212121]"
            >
              {darkMode ? (
                <Sun aria-hidden="true" className="h-4 w-4" />
              ) : (
                <Moon aria-hidden="true" className="h-4 w-4" />
              )}
            </button>
          </nav>
        </div>
      </header>

      <main id="main-content" tabIndex={-1} className="mx-auto max-w-[1440px] px-6 py-6">
        {error && (
          <div
            role="alert"
            aria-live="assertive"
            className="mb-5 rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs font-medium text-red-700 dark:text-red-300"
          >
            {error}
          </div>
        )}

        <section
          aria-label="Mission telemetry key performance indicators"
          aria-live="polite"
          aria-atomic="false"
          className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4"
        >
          <div className="dashboard-reveal kpi-card rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] p-4 dark:border-white/[0.08] dark:bg-[#2F2F2F]">
            <p className="text-xs font-medium text-[#6E6E80] dark:text-[#9B9B9F]">Edge FPS</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
              {animatedFps !== null ? `${animatedFps.toFixed(1)}` : "—"}
            </p>
          </div>

          <div className="dashboard-reveal kpi-card rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] p-4 dark:border-white/[0.08] dark:bg-[#2F2F2F]">
            <p className="text-xs font-medium text-[#6E6E80] dark:text-[#9B9B9F]">
              Georef Mean Error vs 10m Target
            </p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
              {animatedMeanErr !== null && vision
                ? `${animatedMeanErr.toFixed(2)}m / ${vision.georef_metrics.target_m}m`
                : "—"}
            </p>
          </div>

          <div className="dashboard-reveal kpi-card rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] p-4 dark:border-white/[0.08] dark:bg-[#2F2F2F]">
            <p className="text-xs font-medium text-[#6E6E80] dark:text-[#9B9B9F]">
              Active Detections
            </p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
              {animatedDetections !== null ? `${Math.round(animatedDetections)}` : "—"}
            </p>
          </div>

          <div className="dashboard-reveal kpi-card rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] p-4 dark:border-white/[0.08] dark:bg-[#2F2F2F]">
            <p className="text-xs font-medium text-[#6E6E80] dark:text-[#9B9B9F]">
              Blocked Roads %
            </p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
              {animatedBlockedPct !== null ? `${animatedBlockedPct.toFixed(1)}%` : "—"}
            </p>
          </div>
        </section>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
          <VideoTelemetryPanel vision={vision} loading={loading} />
          <TacticalMapPanel vision={vision} spatial={spatial} loading={loading} />
          <AgentDispatchPanel dispatch={dispatch} loading={loading} />
        </div>
      </main>
    </div>
  );
}
