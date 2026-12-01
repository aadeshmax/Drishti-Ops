import { useEffect, useState } from "react";

interface BootOverlayProps {
  onComplete: () => void;
}

const LOGO_CANDIDATES = [
  "/drishti-logo.png",
  "/drishti-logo.svg",
  "/logo.png",
];

export default function BootOverlay({ onComplete }: BootOverlayProps) {
  const [progress, setProgress] = useState(0);
  const [dissolving, setDissolving] = useState(false);
  const [logoIndex, setLogoIndex] = useState(0);

  useEffect(() => {
    const start = performance.now();
    const fillDurationMs = 1280;
    let rafId = 0;

    const tick = (now: number) => {
      const elapsed = now - start;
      const ratio = Math.min(1, elapsed / fillDurationMs);
      const eased = 1 - Math.pow(1 - ratio, 3);
      setProgress(Math.round(eased * 100));
      if (ratio < 1) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    rafId = window.requestAnimationFrame(tick);

    const dissolveTimer = window.setTimeout(() => {
      setDissolving(true);
    }, 1300);

    const completeTimer = window.setTimeout(() => {
      onComplete();
    }, 1600);

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onComplete();
      }
    };
    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.clearTimeout(dissolveTimer);
      window.clearTimeout(completeTimer);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [onComplete]);

  const handleSkip = () => {
    setDissolving(true);
    window.setTimeout(() => {
      onComplete();
    }, 180);
  };

  const hasLogo = logoIndex < LOGO_CANDIDATES.length;

  return (
    <div
      role="status"
      aria-live="polite"
      aria-atomic="true"
      aria-label="ISRO DMSP Tactical Boot Sequence"
      style={{ zIndex: 9999 }}
      className={`fixed inset-0 z-[9999] flex items-center justify-center bg-[#FFFFFF]/95 px-6 backdrop-blur-xl transition-opacity duration-300 ease-out dark:bg-[#171717]/95 ${
        dissolving ? "pointer-events-none opacity-0" : "opacity-100"
      }`}
    >
      <div className="flex w-full max-w-md flex-col items-center rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] px-8 py-9 text-center dark:border-white/[0.08] dark:bg-[#2F2F2F]">
        {/* Orbital Radar Sweep Ring + Center Emblem */}
        <div className="relative flex h-28 w-28 items-center justify-center">
          {/* Outer Static Hairline Ring */}
          <svg
            viewBox="0 0 120 120"
            className="absolute inset-0 h-full w-full"
            aria-hidden="true"
          >
            <circle
              cx="60"
              cy="60"
              r="56"
              fill="none"
              stroke="currentColor"
              strokeWidth="1"
              className="text-[#E5E7EB] dark:text-white/[0.12]"
            />
            <circle
              cx="60"
              cy="60"
              r="46"
              fill="none"
              stroke="currentColor"
              strokeWidth="1"
              strokeDasharray="3 5"
              className="text-[#6E6E80]/40 dark:text-[#9B9B9F]/35"
            />
          </svg>

          {/* Animated Orbital Sweep Arc */}
          <svg
            viewBox="0 0 120 120"
            className="boot-orbital-sweep absolute inset-0 h-full w-full"
            aria-hidden="true"
          >
            <circle
              cx="60"
              cy="60"
              r="56"
              fill="none"
              stroke="#0071E3"
              strokeWidth="2"
              strokeLinecap="round"
              strokeDasharray="76 280"
            />
            <circle cx="60" cy="4" r="2.5" fill="#0071E3" />
          </svg>

          {/* Center Drishti-Ops Logo Emblem */}
          <div className="relative z-10 flex h-20 w-20 items-center justify-center overflow-hidden rounded-full border border-[#E5E7EB] bg-[#FFFFFF] p-1 dark:border-white/[0.1] dark:bg-[#171717]">
            {hasLogo ? (
              <img
                src={LOGO_CANDIDATES[logoIndex]}
                alt="Drishti-Ops Emblem"
                onError={() => setLogoIndex((prev) => prev + 1)}
                className="h-full w-full rounded-full object-contain"
              />
            ) : (
              <svg
                viewBox="0 0 48 48"
                className="h-11 w-11 text-[#0D0D0D] dark:text-[#ECECEC]"
                fill="none"
                aria-hidden="true"
              >
                <circle cx="24" cy="24" r="19" stroke="currentColor" strokeWidth="2.2" />
                <path
                  d="M9 24C13 17.5 18 14.5 24 14.5C30 14.5 35 17.5 39 24C35 30.5 30 33.5 24 33.5C18 33.5 13 30.5 9 24Z"
                  stroke="currentColor"
                  strokeWidth="2"
                />
                <circle cx="24" cy="24" r="4.5" stroke="#0071E3" strokeWidth="2" />
              </svg>
            )}
          </div>
        </div>

        {/* Title */}
        <h1 className="mt-6 text-sm font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
          DRISHTI-OPS // ISRO DMSP AGENTIC COMMAND
        </h1>

        {/* NavIC L5/S Lock Indicator */}
        <div className="mt-2.5 inline-flex items-center gap-2 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-1 dark:border-white/[0.08] dark:bg-[#171717]">
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              progress >= 95 ? "bg-emerald-500" : "bg-[#0071E3]"
            }`}
          />
          <span className="font-mono text-[10px] font-medium tracking-wide text-[#6E6E80] dark:text-[#9B9B9F]">
            ACQUIRING NAVIC IRNSS L5/S LOCK · VELACHERY-ADYAR SECTOR
          </span>
        </div>

        {/* Smooth Progress Bar */}
        <div className="mt-5 w-full">
          <div
            role="progressbar"
            aria-label="NavIC IRNSS L5/S lock acquisition progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={progress}
            className="h-1.5 w-full overflow-hidden rounded-full bg-[#E5E7EB] dark:bg-white/[0.08]"
          >
            <div
              className="h-full rounded-full bg-[#0D0D0D] transition-[width] duration-75 ease-out dark:bg-[#ECECEC]"
              style={{ width: `${progress}%` }}
            />
          </div>
          <div className="mt-2 flex items-center justify-between font-mono text-[10px] text-[#6E6E80] dark:text-[#9B9B9F]">
            <span>{progress >= 95 ? "NAVIC LOCK ACQUIRED" : "SYNCING SAR + UAV TELEMETRY"}</span>
            <span>{progress}%</span>
          </div>
        </div>

        {/* Skip Button */}
        <button
          type="button"
          onClick={handleSkip}
          aria-label="Skip tactical boot sequence"
          className="mt-5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-4 py-1.5 text-[11px] font-medium text-[#6E6E80] transition-all duration-200 ease-out hover:text-[#0D0D0D] active:scale-[0.98] dark:border-white/[0.08] dark:bg-[#171717] dark:text-[#9B9B9F] dark:hover:text-[#ECECEC]"
        >
          Skip Boot Sequence
        </button>
      </div>
    </div>
  );
}
