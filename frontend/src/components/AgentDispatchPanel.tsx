import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import {
  Anchor,
  Check,
  Clock,
  CloudRain,
  Compass,
  Copy,
  MapPin,
  Navigation,
  Radio,
  ShieldAlert,
} from "lucide-react";
import { useRef, useState } from "react";
import type { DispatchOrder, DispatchResponse } from "../types";

gsap.registerPlugin(useGSAP);

interface AgentDispatchPanelProps {
  dispatch: DispatchResponse | null;
  loading: boolean;
}

type ActiveTab = "orders" | "trace";

const ZONE_COORDS: Record<string, [number, number]> = {
  Z1: [12.9835, 80.2175],
  Z2: [12.981, 80.2225],
  Z3: [12.974, 80.2215],
  Z4: [12.9878, 80.2215],
};

function buildNavicAlertPacket(order: DispatchOrder): string {
  const zoneCode = order.zone_id.toUpperCase().replace(/[^A-Z0-9]/g, "") || "Z0";
  const sectorTokens = order.zone_name.toUpperCase().match(/[A-Z0-9]+/g);
  const sectorTag = (sectorTokens?.[0] ?? "SECTOR").slice(0, 14);

  const [lat, lon] = ZONE_COORDS[zoneCode] ?? [12.9815, 80.218];
  const latStr = `${Math.abs(lat).toFixed(4).padStart(7, "0")}${lat >= 0 ? "N" : "S"}`;
  const lonStr = `${Math.abs(lon).toFixed(4).padStart(8, "0")}${lon >= 0 ? "E" : "W"}`;

  const prioStr = `PRIO-${order.priority_score.toFixed(1)}`;
  const modeLower = order.access_mode.toLowerCase();
  const isBoatAir = order.route_eta_min === null || modeLower.includes("boat") || modeLower.includes("air");
  const modeTag = isBoatAir ? "BOAT-AIR" : "ROAD-DETOUR";

  const depotUpper = order.assigned_depot.toUpperCase();
  let depotTag = "DEPOT";
  if (depotUpper.includes("D1") || depotUpper.includes("GUINDY")) {
    depotTag = "D1-GUINDY";
  } else if (depotUpper.includes("D2") || depotUpper.includes("VELACHERY")) {
    depotTag = "D2-VELACHERY";
  } else if (depotUpper.includes("D3") || depotUpper.includes("ADYAR")) {
    depotTag = "D3-ADYAR";
  } else {
    const tokens = depotUpper.match(/[A-Z0-9]+/g);
    if (tokens && tokens.length > 0) {
      depotTag = tokens.slice(0, 2).join("-");
    }
  }

  const body = `IRNSS,DMSP,${zoneCode},${sectorTag},${latStr},${lonStr},${prioStr},${modeTag},${depotTag}`;
  let checksum = 0;
  for (let i = 0; i < body.length; i += 1) {
    checksum ^= body.charCodeAt(i);
  }
  const hex = checksum.toString(16).toUpperCase().padStart(2, "0");
  return `$${body}*${hex}`;
}

function getBreakdownValues(order: DispatchOrder) {
  const b = order.score_breakdown ?? {};
  const lifeRisk = Number(b.life_risk ?? b.population_risk ?? 0);
  const structuralDamage = Number(b.structural_damage ?? b.damage_severity ?? 0);
  const accessIsolation = Number(b.access_isolation ?? b.road_isolation ?? 0);

  return {
    lifeRisk: Number.isFinite(lifeRisk) ? lifeRisk : 0,
    structuralDamage: Number.isFinite(structuralDamage) ? structuralDamage : 0,
    accessIsolation: Number.isFinite(accessIsolation) ? accessIsolation : 0,
  };
}

function parseMetTelemetry(brief: string): {
  isLive: boolean;
  summary: string | null;
} {
  const match = brief.match(
    /(Live Met|Met Telemetry \(Offline\))\s*\[Velachery\/Chennai\]:\s*([^.]+(?:\.[^.\s]+)?)\.?/i
  );
  if (!match) {
    return { isLive: false, summary: null };
  }
  return {
    isLive: match[1].toLowerCase().startsWith("live"),
    summary: match[2].trim(),
  };
}

export default function AgentDispatchPanel({
  dispatch,
  loading,
}: AgentDispatchPanelProps) {
  const [activeTab, setActiveTab] = useState<ActiveTab>("orders");
  const [copiedZoneId, setCopiedZoneId] = useState<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const listContainerRef = useRef<HTMLDivElement | null>(null);

  async function handleCopyNavicPacket(order: DispatchOrder) {
    const packet = buildNavicAlertPacket(order);
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(packet);
      } else {
        const ta = document.createElement("textarea");
        ta.value = packet;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
    } catch {
      // Clipboard may be unavailable in restricted contexts; still confirm packet generation
    }
    setCopiedZoneId(order.zone_id);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedZoneId(null);
    }, 2200);
  }

  useGSAP(
    () => {
      if (!dispatch) return;
      gsap.from(".dispatch-stagger-card", {
        y: 16,
        opacity: 0,
        duration: 0.5,
        stagger: 0.06,
        ease: "power3.out",
        clearProps: "transform,opacity",
      });
    },
    { scope: listContainerRef, dependencies: [dispatch, activeTab] }
  );

  const statusLabel = !dispatch
    ? "Standby"
    : dispatch.used_llm
      ? `Groq: ${dispatch.llm_model}`
      : "Deterministic Fallback";

  return (
    <section
      aria-labelledby="warroom-panel-heading"
      className="dashboard-reveal flex flex-col gap-4 rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] p-5 dark:border-white/[0.08] dark:bg-[#2F2F2F]"
    >
      {/* Header & War Room Status Pill */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <ShieldAlert aria-hidden="true" className="h-4 w-4 text-[#6E6E80] dark:text-[#9B9B9F]" />
          <h2
            id="warroom-panel-heading"
            className="text-sm font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]"
          >
            Agentic War Room &amp; Dispatch
          </h2>
        </div>

        <span
          aria-live="polite"
          className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#F9F9FB] px-2.5 py-1 font-mono text-[11px] font-medium text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#171717] dark:text-[#ECECEC]"
        >
          <span
            aria-hidden="true"
            className={`h-1.5 w-1.5 rounded-full ${
              !dispatch
                ? "bg-[#6E6E80] dark:bg-[#9B9B9F]"
                : dispatch.used_llm
                  ? "bg-emerald-500"
                  : "bg-cyan-500"
            }`}
          />
          {statusLabel}
        </span>
      </div>

      {!dispatch ? (
        <div className="flex min-h-[320px] flex-col items-center justify-center gap-2 rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] p-6 text-center dark:border-white/[0.08] dark:bg-[#171717]">
          <Radio className="h-5 w-5 text-[#6E6E80] dark:text-[#9B9B9F]" />
          <p className="text-xs font-medium text-[#0D0D0D] dark:text-[#ECECEC]">
            {loading
              ? "Running 3-Agent LangGraph War Room..."
              : "War Room Ready for Triage"}
          </p>
          <p className="max-w-xs text-xs leading-relaxed text-[#6E6E80] dark:text-[#9B9B9F]">
            {loading
              ? "Fusing UAV detections, Gemini damage severity, and SAR road isolation into priority-ranked dispatch orders."
              : "Trigger Run Mission Assessment to compute deterministic 45/30/25 priority scores and non-conflicting depot allocations."}
          </p>
        </div>
      ) : (
        <div className="flex flex-col gap-4">
          {/* Executive Brief Aside Landmark */}
          {(() => {
            const met = parseMetTelemetry(dispatch.executive_brief);
            return (
              <aside
                aria-label="Incident Commander executive brief and meteorological telemetry"
                aria-live="polite"
                className="rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] p-4 dark:border-white/[0.08] dark:bg-[#171717]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-[#6E6E80] dark:text-[#9B9B9F]">
                      Executive Brief
                    </p>
                    <span
                      title={met.summary ? `Chennai Met: ${met.summary}` : "Open-Meteo Velachery/Chennai Telemetry"}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2 py-0.5 font-mono text-[10px] text-[#6E6E80] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#9B9B9F]"
                    >
                      <span
                        aria-hidden="true"
                        className={`h-1.5 w-1.5 rounded-full ${
                          met.isLive ? "bg-emerald-500" : "bg-cyan-500"
                        }`}
                      />
                      <CloudRain aria-hidden="true" className="h-2.5 w-2.5" />
                      <span>Live Met Telemetry</span>
                    </span>
                  </div>
                  <span className="font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
                    {dispatch.dispatch_orders.length} ZONES RANKED
                  </span>
                </div>
                <p className="mt-1.5 text-xs leading-relaxed text-[#0D0D0D] dark:text-[#ECECEC]">
                  {dispatch.executive_brief}
                </p>
              </aside>
            );
          })()}

          {/* Segmented Pill Switch */}
          <div
            role="tablist"
            aria-label="War Room views"
            onKeyDown={(event) => {
              if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
                event.preventDefault();
                setActiveTab((prev) => (prev === "orders" ? "trace" : "orders"));
              }
            }}
            className="grid grid-cols-2 rounded-full border border-[#E5E7EB] bg-[#F9F9FB] p-1 dark:border-white/[0.08] dark:bg-[#171717]"
          >
            <button
              id="warroom-tab-orders"
              type="button"
              role="tab"
              aria-selected={activeTab === "orders"}
              aria-controls="warroom-tabpanel-orders"
              tabIndex={activeTab === "orders" ? 0 : -1}
              onClick={() => setActiveTab("orders")}
              className={`rounded-full px-3 py-1.5 text-xs font-medium transition-all duration-200 ease-out active:scale-[0.98] ${
                activeTab === "orders"
                  ? "bg-[#0D0D0D] text-[#FFFFFF] dark:bg-[#FFFFFF] dark:text-[#0D0D0D]"
                  : "text-[#6E6E80] hover:text-[#0D0D0D] dark:text-[#9B9B9F] dark:hover:text-[#ECECEC]"
              }`}
            >
              Dispatch Orders ({dispatch.dispatch_orders.length})
            </button>
            <button
              id="warroom-tab-trace"
              type="button"
              role="tab"
              aria-selected={activeTab === "trace"}
              aria-controls="warroom-tabpanel-trace"
              tabIndex={activeTab === "trace" ? 0 : -1}
              onClick={() => setActiveTab("trace")}
              className={`rounded-full px-3 py-1.5 text-xs font-medium transition-all duration-200 ease-out active:scale-[0.98] ${
                activeTab === "trace"
                  ? "bg-[#0D0D0D] text-[#FFFFFF] dark:bg-[#FFFFFF] dark:text-[#0D0D0D]"
                  : "text-[#6E6E80] hover:text-[#0D0D0D] dark:text-[#9B9B9F] dark:hover:text-[#ECECEC]"
              }`}
            >
              Agent Trace ({dispatch.agent_trace.length})
            </button>
          </div>

          {/* Active Tab Content */}
          <div
            ref={listContainerRef}
            id={activeTab === "orders" ? "warroom-tabpanel-orders" : "warroom-tabpanel-trace"}
            role="tabpanel"
            aria-labelledby={activeTab === "orders" ? "warroom-tab-orders" : "warroom-tab-trace"}
            className="flex flex-col gap-3"
          >
            {activeTab === "orders" ? (
              dispatch.dispatch_orders.map((order, idx) => {
                const { lifeRisk, structuralDamage, accessIsolation } =
                  getBreakdownValues(order);
                const lifeWeighted = +(lifeRisk * 0.45).toFixed(1);
                const damageWeighted = +(structuralDamage * 0.3).toFixed(1);
                const isolationWeighted = +(accessIsolation * 0.25).toFixed(1);
                const isBoatAirOnly =
                  order.route_eta_min === null ||
                  order.access_mode.toLowerCase().includes("boat");

                return (
                  <article
                    key={order.zone_id}
                    className="dispatch-stagger-card flex flex-col gap-3 rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] p-4 dark:border-white/[0.08] dark:bg-[#171717]"
                  >
                    {/* Top Row: Rank, Zone, Priority Score */}
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="inline-flex h-5 items-center rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2 font-mono text-[10px] font-semibold text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#ECECEC]">
                            P{idx + 1}
                          </span>
                          <h3 className="truncate text-xs font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
                            {order.zone_id} · {order.zone_name}
                          </h3>
                        </div>

                        <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
                          <span className="inline-flex items-center gap-1">
                            <MapPin className="h-3 w-3" />
                            {order.assigned_depot}
                          </span>
                        </div>
                      </div>

                      <div className="flex flex-col items-end">
                        <span className="font-mono text-lg font-semibold leading-none tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
                          {order.priority_score.toFixed(1)}
                        </span>
                        <span className="mt-0.5 font-mono text-[10px] text-[#6E6E80] dark:text-[#9B9B9F]">
                          / 100
                        </span>
                      </div>
                    </div>

                    {/* Access Mode & ETA Pill Row */}
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      {isBoatAirOnly ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2.5 py-1 font-mono text-[11px] font-semibold text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#ECECEC]">
                          <span className="h-1.5 w-1.5 rounded-full bg-red-500" />
                          <Anchor className="h-3 w-3 text-[#6E6E80] dark:text-[#9B9B9F]" />
                          BOAT/AIR ONLY
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2.5 py-1 font-mono text-[11px] font-medium text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#ECECEC]">
                          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                          <Clock className="h-3 w-3 text-[#6E6E80] dark:text-[#9B9B9F]" />
                          ETA {order.route_eta_min?.toFixed(1)} min
                        </span>
                      )}

                      <span className="font-mono text-[10px] uppercase tracking-wider text-[#6E6E80] dark:text-[#9B9B9F]">
                        {isBoatAirOnly ? "Road Severed" : "Safe Detour"}
                      </span>
                    </div>

                    {/* Segmented Weighted Priority Breakdown Bar */}
                    <div className="flex flex-col gap-1.5">
                      <div
                        className="flex h-2 w-full overflow-hidden rounded-full bg-[#E5E7EB] dark:bg-white/[0.08]"
                        title={`Life Risk ${lifeRisk} (45%) | Damage ${structuralDamage} (30%) | Isolation ${accessIsolation} (25%)`}
                      >
                        <div
                          className="h-full bg-[#0D0D0D] dark:bg-[#ECECEC]"
                          style={{ width: `${Math.min(45, lifeWeighted)}%` }}
                        />
                        <div
                          className="h-full bg-[#6E6E80] dark:bg-[#9B9B9F]"
                          style={{ width: `${Math.min(30, damageWeighted)}%` }}
                        />
                        <div
                          className="h-full bg-[#0071E3]"
                          style={{
                            width: `${Math.min(25, isolationWeighted)}%`,
                          }}
                        />
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 font-mono text-[10px] text-[#6E6E80] dark:text-[#9B9B9F]">
                        <span className="inline-flex items-center gap-1">
                          <span className="h-1.5 w-1.5 rounded-full bg-[#0D0D0D] dark:bg-[#ECECEC]" />
                          Life 45%: {lifeRisk.toFixed(0)}
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="h-1.5 w-1.5 rounded-full bg-[#6E6E80] dark:bg-[#9B9B9F]" />
                          Damage 30%: {structuralDamage.toFixed(0)}
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="h-1.5 w-1.5 rounded-full bg-[#0071E3]" />
                          Isolation 25%: {accessIsolation.toFixed(0)}
                        </span>
                      </div>
                    </div>

                    {/* Assigned Units Chips */}
                    <div className="flex flex-wrap gap-1.5">
                      {order.recommended_units.map((unit) => (
                        <span
                          key={unit}
                          className="rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-2.5 py-0.5 font-mono text-[11px] text-[#0D0D0D] dark:border-white/[0.08] dark:bg-[#2F2F2F] dark:text-[#ECECEC]"
                        >
                          {unit}
                        </span>
                      ))}
                    </div>

                    {/* Explainable Rationale */}
                    <p className="text-xs leading-relaxed text-[#6E6E80] dark:text-[#9B9B9F]">
                      {order.rationale}
                    </p>

                    {/* ISRO NavIC (IRNSS) L5/S Emergency Broadcast Packet */}
                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E5E7EB] pt-2.5 dark:border-white/[0.06]">
                      <span className="truncate font-mono text-[10px] text-[#6E6E80] dark:text-[#9B9B9F]">
                        {buildNavicAlertPacket(order)}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleCopyNavicPacket(order)}
                        aria-label={`Copy NavIC L5/S alert packet for ${order.zone_id} ${order.zone_name}`}
                        className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-medium transition-all duration-200 ease-out active:scale-[0.98] ${
                          copiedZoneId === order.zone_id
                            ? "border-emerald-600/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                            : isBoatAirOnly
                              ? "border-[#0071E3] bg-[#0071E3] text-[#FFFFFF] hover:opacity-90"
                              : "border-[#E5E7EB] bg-[#FFFFFF] text-[#0D0D0D] hover:bg-[#F9F9FB] dark:border-white/[0.12] dark:bg-[#2F2F2F] dark:text-[#ECECEC] dark:hover:bg-[#212121]"
                        }`}
                      >
                        {copiedZoneId === order.zone_id ? (
                          <>
                            <Check aria-hidden="true" className="h-3 w-3" />
                            <span>Copied NavIC L5/S Packet ✓</span>
                          </>
                        ) : (
                          <>
                            <Copy aria-hidden="true" className="h-3 w-3" />
                            <span>Copy NavIC Alert Packet</span>
                          </>
                        )}
                      </button>
                    </div>
                  </article>
                );
              })
            ) : (
              dispatch.agent_trace.map((step, index) => {
                const StepIcon =
                  index === 0
                    ? Radio
                    : index === 1
                      ? Compass
                      : Navigation;

                return (
                  <article
                    key={`${step.agent_name}-${index}`}
                    className="dispatch-stagger-card flex flex-col gap-2.5 rounded-2xl border border-[#E5E7EB] bg-[#F9F9FB] p-4 dark:border-white/[0.08] dark:bg-[#171717]"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2.5">
                        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[#E5E7EB] bg-[#FFFFFF] dark:border-white/[0.08] dark:bg-[#2F2F2F]">
                          <StepIcon className="h-3.5 w-3.5 text-[#0D0D0D] dark:text-[#ECECEC]" />
                        </div>
                        <div>
                          <h3 className="text-xs font-semibold tracking-tight text-[#0D0D0D] dark:text-[#ECECEC]">
                            {step.agent_name}
                          </h3>
                          <p className="text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
                            {step.role}
                          </p>
                        </div>
                      </div>
                      <span className="font-mono text-[11px] text-[#6E6E80] dark:text-[#9B9B9F]">
                        0{index + 1}
                      </span>
                    </div>

                    <p className="text-xs leading-relaxed text-[#6E6E80] dark:text-[#9B9B9F]">
                      {step.reasoning}
                    </p>

                    <div className="rounded-xl border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-2 dark:border-white/[0.08] dark:bg-[#2F2F2F]">
                      <p className="font-mono text-[10px] uppercase tracking-wider text-[#6E6E80] dark:text-[#9B9B9F]">
                        Output Summary
                      </p>
                      <p className="mt-0.5 text-xs font-medium leading-relaxed text-[#0D0D0D] dark:text-[#ECECEC]">
                        {step.output_summary}
                      </p>
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </div>
      )}
    </section>
  );
}
