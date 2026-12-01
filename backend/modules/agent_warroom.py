"""3-Agent LangGraph War Room for deterministic flood triage, Groq synthesis, and NavIC dispatch."""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from schemas import (
    AgentStep,
    DispatchOrder,
    DispatchResponse,
    SpatialResponse,
    VisionResponse,
)

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_mission.json"
GROQ_MODEL = "openai/gpt-oss-120b"
OPEN_METEO_CHENNAI_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=12.9815&longitude=80.2180"
    "&current=precipitation,rain,wind_speed_10m,surface_pressure"
)


class WarRoomState(TypedDict):
    vision: VisionResponse
    spatial: SpatialResponse
    seed: dict[str, Any]
    weather: dict[str, Any]
    zone_perception: dict[str, dict[str, Any]]
    zone_spatial: dict[str, dict[str, Any]]
    dispatch_orders: list[DispatchOrder]
    agent_trace: list[AgentStep]
    executive_brief: str
    used_llm: bool
    llm_model: str


_WEATHER_CACHE: tuple[float, dict[str, Any]] | None = None
_WEATHER_TTL_S = 60.0


def _fetch_chennai_weather(timeout_s: float = 2.5) -> dict[str, Any]:
    """Fetch live Velachery/Chennai weather from Open-Meteo with 60s memoization and offline fallback."""
    global _WEATHER_CACHE
    now = time.monotonic()
    if _WEATHER_CACHE is not None and (now - _WEATHER_CACHE[0]) < _WEATHER_TTL_S:
        return _WEATHER_CACHE[1]

    fallback = {
        "is_live": False,
        "source": "offline-fallback",
        "precipitation_mm": 18.4,
        "rain_mm": 18.4,
        "wind_speed_kmh": 42.0,
        "surface_pressure_hpa": 1001.2,
    }
    try:
        req = urllib.request.Request(
            OPEN_METEO_CHENNAI_URL,
            headers={"User-Agent": "Drishti-Ops/1.0 (ISRO-DMSP)"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                _WEATHER_CACHE = (now, fallback)
                return fallback
            data = json.loads(resp.read().decode("utf-8"))
        current = data.get("current") or {}
        live_weather = {
            "is_live": True,
            "source": "open-meteo-live",
            "precipitation_mm": round(float(current.get("precipitation", 0.0)), 1),
            "rain_mm": round(float(current.get("rain", 0.0)), 1),
            "wind_speed_kmh": round(float(current.get("wind_speed_10m", 0.0)), 1),
            "surface_pressure_hpa": round(float(current.get("surface_pressure", 1008.0)), 1),
        }
        _WEATHER_CACHE = (now, live_weather)
        return live_weather
    except Exception:
        _WEATHER_CACHE = (now, fallback)
        return fallback


def _format_weather_clause(weather: dict[str, Any]) -> str:
    """Format meteorological telemetry summary for inclusion in the executive brief."""
    tag = "Live Met" if weather.get("is_live") else "Met Telemetry (Offline)"
    precip = float(weather.get("precipitation_mm", 0.0))
    wind = float(weather.get("wind_speed_kmh", 0.0))
    pressure = float(weather.get("surface_pressure_hpa", 1008.0))
    return (
        f"{tag} [Velachery/Chennai]: {precip:.1f} mm/h precip, "
        f"{wind:.1f} km/h wind, {pressure:.1f} hPa."
    )


@lru_cache(maxsize=1)
def _load_seed() -> dict[str, Any]:
    """Load and memoize the static crisis seed configuration."""
    with SEED_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS-84 coordinates."""
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _is_zone_road_accessible(az: dict[str, Any]) -> bool:
    if "road_accessible" in az:
        return bool(az["road_accessible"])
    if "accessible" in az:
        return bool(az["accessible"])
    return az.get("route_eta_min") is not None


def _extract_preferred_depot_id(az: dict[str, Any], depots_by_id: dict[str, dict[str, Any]]) -> str | None:
    for key in ("assigned_depot", "nearest_depot", "depot_id", "best_depot"):
        val = az.get(key)
        if isinstance(val, str) and val in depots_by_id:
            return val
    return None


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return cleaned[start_idx : end_idx + 1]
    return cleaned


_DEPOT_NAVIC_TAGS: dict[str, str] = {
    "D1": "D1-GUINDY",
    "D2": "D2-VELACHERY",
    "D3": "D3-ADYAR",
    "GUINDY": "D1-GUINDY",
    "VELACHERY": "D2-VELACHERY",
    "ADYAR": "D3-ADYAR",
}


def build_navic_emergency_packet(
    zone_id: str,
    zone_name: str,
    lat: float,
    lon: float,
    priority_score: float,
    access_mode: str,
    assigned_depot: str,
) -> str:
    """Build an ISRO DMSP / NavIC (IRNSS) L5/S-band NMEA-style emergency alert packet with XOR checksum."""
    zone_code = re.sub(r"[^A-Z0-9]", "", zone_id.upper()) or "Z0"
    sector_tokens = re.findall(r"[A-Za-z0-9]+", zone_name.upper())
    sector_tag = (sector_tokens[0] if sector_tokens else "SECTOR")[:14]

    lat_hemi = "N" if lat >= 0 else "S"
    lon_hemi = "E" if lon >= 0 else "W"
    lat_str = f"{abs(lat):07.4f}{lat_hemi}"
    lon_str = f"{abs(lon):08.4f}{lon_hemi}"

    prio_str = f"PRIO-{float(priority_score):.1f}"
    mode_lower = (access_mode or "").lower()
    mode_tag = "BOAT-AIR" if ("boat" in mode_lower or "air" in mode_lower) else "ROAD-DETOUR"

    depot_upper = (assigned_depot or "").upper()
    depot_tag = None
    for key, tag in _DEPOT_NAVIC_TAGS.items():
        if key in depot_upper:
            depot_tag = tag
            break
    if depot_tag is None:
        depot_tokens = re.findall(r"[A-Za-z0-9]+", depot_upper)
        depot_tag = "-".join(depot_tokens[:2]) if depot_tokens else "DEPOT"

    body = f"IRNSS,DMSP,{zone_code},{sector_tag},{lat_str},{lon_str},{prio_str},{mode_tag},{depot_tag}"
    checksum = 0
    for ch in body:
        checksum ^= ord(ch)
    return f"${body}*{checksum:02X}"


def _perception_damage_analyst(state: WarRoomState) -> dict[str, Any]:
    """Node 1: Fuse per-zone UAV detections and Gemini VisualDamageReport into life_risk & structural_damage."""
    vision = state["vision"]
    seed = state["seed"]

    zones = seed.get("zones", [])
    sar_depth_by_zone: dict[str, float] = {}
    for poly in seed.get("sar_flood_polygons", []):
        zid = poly.get("zone_id")
        if zid:
            sar_depth_by_zone[zid] = max(
                sar_depth_by_zone.get(zid, 0.0),
                float(poly.get("water_depth_est_m", 0.0)),
            )

    det_by_zone: dict[str, list[Any]] = {z["id"]: [] for z in zones}
    for det in vision.detections:
        det_by_zone.setdefault(det.zone_id, []).append(det)

    vdr = vision.visual_damage_report
    severity_text = (vdr.flood_severity or "").lower()
    if any(k in severity_text for k in ("critical", "extreme", "severe")):
        gemini_life_boost = 9.0
        gemini_struct_boost = 7.0
    elif "high" in severity_text:
        gemini_life_boost = 6.0
        gemini_struct_boost = 5.0
    else:
        gemini_life_boost = 3.0
        gemini_struct_boost = 2.0

    hazard_bonus = min(6.0, len(vdr.visible_hazards) * 1.5)

    zone_perception: dict[str, dict[str, Any]] = {}
    for z in zones:
        zid = z["id"]
        zdets = det_by_zone.get(zid, [])

        persons = [d for d in zdets if d.object_class == "person"]
        vehicles = [d for d in zdets if d.object_class == "vehicle"]
        destroyed = [d for d in zdets if d.object_class == "building_destroyed"]
        damaged = [d for d in zdets if d.object_class == "building_damaged"]
        road_blocked = [d for d in zdets if d.object_class == "road_blocked"]

        critical_count = sum(1 for d in zdets if d.severity == "critical")
        high_count = sum(1 for d in zdets if d.severity == "high")

        pop = float(z.get("population_at_risk", 0))
        vuln = float(z.get("vulnerable_ratio", 0.2))
        water_depth = sar_depth_by_zone.get(zid, 0.0)

        # Deterministic Life Risk (0-100)
        pop_component = min(32.0, (pop / 6000.0) * 32.0)
        vuln_component = min(20.0, vuln * 50.0)
        person_component = sum(
            20.0 + (8.0 if d.severity == "critical" else 4.0 if d.severity == "high" else 0.0)
            for d in persons
        )
        vehicle_component = len(vehicles) * 5.0
        life_risk = round(
            min(
                100.0,
                max(
                    5.0,
                    pop_component
                    + vuln_component
                    + person_component
                    + vehicle_component
                    + (gemini_life_boost if (persons or water_depth > 0.0) else 2.0),
                ),
            ),
            1,
        )

        # Deterministic Structural Damage (0-100)
        struct_raw = (
            len(destroyed) * 44.0
            + len(damaged) * 24.0
            + len(road_blocked) * 16.0
            + critical_count * 6.0
            + high_count * 3.0
            + water_depth * 6.5
            + (gemini_struct_boost + hazard_bonus if (destroyed or damaged or road_blocked) else 2.0)
        )
        structural_damage = round(min(100.0, max(5.0, struct_raw)), 1)

        zone_perception[zid] = {
            "zone_id": zid,
            "zone_name": z["name"],
            "life_risk": life_risk,
            "structural_damage": structural_damage,
            "person_count": len(persons),
            "vehicle_count": len(vehicles),
            "destroyed_count": len(destroyed),
            "damaged_count": len(damaged),
            "road_blocked_det_count": len(road_blocked),
            "critical_count": critical_count,
            "high_count": high_count,
            "total_detections": len(zdets),
            "population_at_risk": int(pop),
            "vulnerable_ratio": vuln,
            "water_depth_m": water_depth,
        }

    ranked_by_risk = sorted(
        zone_perception.values(),
        key=lambda item: (item["life_risk"] + item["structural_damage"]),
        reverse=True,
    )
    top = ranked_by_risk[0] if ranked_by_risk else None
    top_summary = (
        f"Highest life/structural risk in {top['zone_id']} ({top['zone_name']}): "
        f"life_risk={top['life_risk']}, structural_damage={top['structural_damage']} "
        f"({top['person_count']} stranded civilians, {top['destroyed_count']} destroyed structures)."
        if top
        else "No active zones detected."
    )

    step = AgentStep(
        agent_name="Perception Analyst",
        role="UAV Telemetry & Gemini Damage Fusion",
        reasoning=(
            f"Fused {len(vision.detections)} georeferenced UAV detections "
            f"(MPE {vision.georef_metrics.mean_error_m:.2f}m vs {vision.georef_metrics.target_m:.0f}m target) "
            f"with {vdr.provider} assessment ({vdr.flood_severity} flood severity; "
            f"{len(vdr.visible_hazards)} visible hazards) across {len(zone_perception)} sectors."
        ),
        output_summary=top_summary,
    )

    return {
        "zone_perception": zone_perception,
        "agent_trace": [*state.get("agent_trace", []), step],
    }


def _spatial_access_reasoner(state: WarRoomState) -> dict[str, Any]:
    """Node 2: Cross-reference SAR flood severing and Dijkstra ETAs to score access_isolation & depot reachability."""
    spatial = state["spatial"]
    seed = state["seed"]
    zone_perception = state["zone_perception"]

    zones_by_id = {z["id"]: z for z in seed.get("zones", [])}
    depots = seed.get("depots", [])
    depots_by_id = {d["id"]: d for d in depots}

    affected_by_id: dict[str, dict[str, Any]] = {}
    for az in spatial.affected_zones:
        zid = az.get("zone_id")
        if zid:
            affected_by_id[zid] = az

    zone_spatial: dict[str, dict[str, Any]] = {}
    isolated_zones: list[str] = []
    accessible_zones: list[str] = []

    for zid, zmeta in zones_by_id.items():
        az = affected_by_id.get(zid, {"zone_id": zid, "zone_name": zmeta["name"]})
        road_accessible = _is_zone_road_accessible(az)
        raw_eta = az.get("route_eta_min")
        route_eta_min = round(float(raw_eta), 1) if raw_eta is not None else None
        preferred_depot_id = _extract_preferred_depot_id(az, depots_by_id)

        # Rank depots by geodesic proximity to zone
        depots_by_dist = sorted(
            depots,
            key=lambda d: _haversine_km(zmeta["center_lat"], zmeta["center_lon"], d["lat"], d["lon"]),
        )
        nearest_depot_ids = [d["id"] for d in depots_by_dist]
        if preferred_depot_id and preferred_depot_id in nearest_depot_ids:
            nearest_depot_ids.remove(preferred_depot_id)
            nearest_depot_ids.insert(0, preferred_depot_id)
        elif nearest_depot_ids:
            preferred_depot_id = nearest_depot_ids[0]

        zp = zone_perception.get(zid, {})
        has_local_block = zp.get("road_blocked_det_count", 0) > 0
        water_depth = float(zp.get("water_depth_m", 0.0))

        if not road_accessible:
            isolated_zones.append(f"{zid} ({zmeta['name']})")
            access_isolation = round(
                min(100.0, 92.0 + min(8.0, spatial.blocked_road_pct * 0.25)),
                1,
            )
            access_mode = "boat_air_only"
        else:
            accessible_zones.append(f"{zid} (ETA {route_eta_min}m)")
            eta_factor = (route_eta_min if route_eta_min is not None else 4.0) * 3.2
            block_factor = spatial.blocked_road_pct * 0.35
            local_block_factor = 10.0 if has_local_block else 0.0
            depth_factor = water_depth * 4.5
            access_isolation = round(
                min(78.0, max(12.0, 15.0 + eta_factor + block_factor + local_block_factor + depth_factor)),
                1,
            )
            access_mode = "road_detour_convoy"

        zone_spatial[zid] = {
            "zone_id": zid,
            "zone_name": az.get("zone_name", zmeta["name"]),
            "road_accessible": road_accessible,
            "route_eta_min": route_eta_min,
            "access_isolation": access_isolation,
            "access_mode": access_mode,
            "preferred_depot_id": preferred_depot_id,
            "ranked_depot_ids": nearest_depot_ids,
        }

    isolated_str = ", ".join(isolated_zones) if isolated_zones else "None"
    accessible_str = ", ".join(accessible_zones) if accessible_zones else "None"

    step = AgentStep(
        agent_name="Spatial Reasoner",
        role="SAR Inundation & Dijkstra Access Planner",
        reasoning=(
            f"Evaluated SAR flood-severed road network ({spatial.blocked_road_pct:.1f}% edges severed) "
            f"across {len(zone_spatial)} zones. Classified road-cut sectors for watercraft/drone insertion "
            f"and verified safe Dijkstra detours from depots D1, D2, and D3."
        ),
        output_summary=(
            f"Boat/Air Only: {isolated_str}. Road Detour Verified: {accessible_str}."
        ),
    )

    return {
        "zone_spatial": zone_spatial,
        "agent_trace": [*state.get("agent_trace", []), step],
    }


def _allocate_units_for_zone(
    zone_id: str,
    priority_score: float,
    road_accessible: bool,
    ranked_depot_ids: list[str],
    water_depth_m: float,
    inventory: dict[str, dict[str, int]],
    depots_by_id: dict[str, dict[str, Any]],
) -> tuple[str, list[str]]:
    """Allocate real depot inventory without double-booking."""
    allocated: list[str] = []

    if not road_accessible:
        # Boat/Air-only sector: select depot with highest available rescue_boats (tie-break by proximity)
        boat_depots = sorted(
            ranked_depot_ids,
            key=lambda did: (
                -inventory[did].get("rescue_boats", 0),
                ranked_depot_ids.index(did),
            ),
        )
        primary_depot = boat_depots[0]
        inv = inventory[primary_depot]

        boats_wanted = 3 if priority_score >= 75.0 else 2
        boats_taken = min(boats_wanted, inv.get("rescue_boats", 0))
        if boats_taken > 0:
            inv["rescue_boats"] -= boats_taken
            label = "Rescue Boat" if boats_taken == 1 else "Rescue Boats"
            allocated.append(f"{boats_taken}x {label} ({primary_depot})")

        drones_wanted = 2 if priority_score >= 75.0 else 1
        drones_taken = min(drones_wanted, inv.get("supply_drones", 0))
        if drones_taken > 0:
            inv["supply_drones"] -= drones_taken
            label = "Supply Drone" if drones_taken == 1 else "Supply Drones"
            allocated.append(f"{drones_taken}x {label} ({primary_depot})")

        squads_taken = min(1, inv.get("ndrf_squads", 0))
        if squads_taken > 0:
            inv["ndrf_squads"] -= squads_taken
            allocated.append(f"{squads_taken}x NDRF Swift-Water Squad ({primary_depot})")

        # If primary depot lacked boats/drones, pull supplement from next available depot
        if not allocated:
            for did in ranked_depot_ids:
                for unit_key, label in (
                    ("rescue_boats", "Rescue Boats"),
                    ("supply_drones", "Supply Drones"),
                    ("ndrf_squads", "NDRF Squad"),
                ):
                    if inventory[did].get(unit_key, 0) > 0:
                        inventory[did][unit_key] -= 1
                        allocated.append(f"1x {label} ({did})")
                        primary_depot = did
                        break
                if allocated:
                    break

        return depots_by_id[primary_depot]["name"], allocated

    # Road-accessible sector: prefer nearest reachable depot that has ambulances or NDRF squads
    primary_depot = ranked_depot_ids[0]
    for did in ranked_depot_ids:
        if inventory[did].get("ambulances", 0) > 0 or inventory[did].get("ndrf_squads", 0) > 0:
            primary_depot = did
            break

    inv = inventory[primary_depot]
    amb_wanted = 2 if priority_score >= 55.0 else 1
    amb_taken = min(amb_wanted, inv.get("ambulances", 0))
    if amb_taken > 0:
        inv["ambulances"] -= amb_taken
        label = "Ambulance" if amb_taken == 1 else "Ambulances"
        allocated.append(f"{amb_taken}x {label} ({primary_depot})")

    squad_wanted = 2 if priority_score >= 70.0 else 1
    squad_taken = min(squad_wanted, inv.get("ndrf_squads", 0))
    if squad_taken > 0:
        inv["ndrf_squads"] -= squad_taken
        label = "NDRF Squad" if squad_taken == 1 else "NDRF Squads"
        allocated.append(f"{squad_taken}x {label} ({primary_depot})")

    # Add tactical boat or supply drone if localized flood depth exists and stock remains
    if water_depth_m >= 1.0 and inv.get("rescue_boats", 0) > 0:
        inv["rescue_boats"] -= 1
        allocated.append(f"1x Rescue Boat ({primary_depot})")
    elif inv.get("supply_drones", 0) > 0:
        inv["supply_drones"] -= 1
        allocated.append(f"1x Supply Drone ({primary_depot})")

    # Fallback if primary depot was depleted
    if not allocated:
        for did in ranked_depot_ids:
            for unit_key, label in (
                ("ambulances", "Ambulance"),
                ("ndrf_squads", "NDRF Squad"),
                ("supply_drones", "Supply Drone"),
            ):
                if inventory[did].get(unit_key, 0) > 0:
                    inventory[did][unit_key] -= 1
                    allocated.append(f"1x {label} ({did})")
                    primary_depot = did
                    break
            if allocated:
                break

    return depots_by_id[primary_depot]["name"], allocated


def _synthesize_with_groq(
    ranked_payload: list[dict[str, Any]],
    blocked_road_pct: float,
    flood_severity: str,
    weather: dict[str, Any],
) -> dict[str, Any] | None:
    """Optional ChatGroq (openai/gpt-oss-120b) synthesis for explainable rationales and executive brief."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None

    try:
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=GROQ_MODEL,
            api_key=api_key,
            temperature=0.1,
            timeout=12,
            max_retries=1,
        )

        system_prompt = (
            "You are the ISRO DMSP Drishti-Ops Incident Commander. "
            "Given deterministic zone triage scores, access modes, live Chennai weather telemetry, and conflict-free depot allocations, "
            "return ONLY valid JSON with keys:\n"
            '  "executive_brief": string (2-3 crisp operational sentences weaving in Chennai wind/precipitation conditions),\n'
            '  "zone_rationales": { "<zone_id>": string (1-2 crisp sentences citing score drivers, access mode, and units) },\n'
            '  "commander_reasoning": string (1-2 concise sentences summarizing triage arbitration).\n'
            "Do NOT alter any numbers, scores, depot names, or unit counts. Output raw JSON only."
        )
        user_payload = {
            "blocked_road_pct": blocked_road_pct,
            "gemini_flood_severity": flood_severity,
            "chennai_weather": weather,
            "ranked_zones": ranked_payload,
        }

        response = llm.invoke(
            [
                ("system", system_prompt),
                ("human", json.dumps(user_payload)),
            ]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = json.loads(_strip_json_fences(content))

        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("executive_brief"), str)
            and isinstance(parsed.get("zone_rationales"), dict)
            and parsed["executive_brief"].strip()
        ):
            return parsed
    except Exception:
        return None

    return None


def _triage_dispatch_commander(state: WarRoomState) -> dict[str, Any]:
    """Node 3: Compute deterministic 45/30/25 priority scores, allocate non-conflicting units, and synthesize brief."""
    vision = state["vision"]
    spatial = state["spatial"]
    seed = state["seed"]
    weather = state["weather"]
    zone_perception = state["zone_perception"]
    zone_spatial = state["zone_spatial"]

    depots = seed.get("depots", [])
    depots_by_id = {d["id"]: d for d in depots}
    remaining_inventory: dict[str, dict[str, int]] = {
        d["id"]: {k: int(v) for k, v in d.get("units", {}).items()} for d in depots
    }

    # 1. Compute strictly deterministic priority scores (0.45 life + 0.30 damage + 0.25 isolation)
    scored_zones: list[dict[str, Any]] = []
    for zid, zp in zone_perception.items():
        zs = zone_spatial[zid]
        life_risk = float(zp["life_risk"])
        structural_damage = float(zp["structural_damage"])
        access_isolation = float(zs["access_isolation"])

        priority_score = round(
            0.45 * life_risk + 0.30 * structural_damage + 0.25 * access_isolation,
            1,
        )
        scored_zones.append(
            {
                "zone_id": zid,
                "zone_name": zs["zone_name"],
                "priority_score": priority_score,
                "life_risk": life_risk,
                "structural_damage": structural_damage,
                "access_isolation": access_isolation,
                "road_accessible": zs["road_accessible"],
                "route_eta_min": zs["route_eta_min"],
                "access_mode": zs["access_mode"],
                "ranked_depot_ids": zs["ranked_depot_ids"],
                "perception": zp,
            }
        )

    scored_zones.sort(key=lambda item: item["priority_score"], reverse=True)

    # 2. Allocate depot resources in strict priority order without double-booking
    staged_orders: list[dict[str, Any]] = []
    for item in scored_zones:
        depot_name, units = _allocate_units_for_zone(
            zone_id=item["zone_id"],
            priority_score=item["priority_score"],
            road_accessible=item["road_accessible"],
            ranked_depot_ids=item["ranked_depot_ids"],
            water_depth_m=float(item["perception"].get("water_depth_m", 0.0)),
            inventory=remaining_inventory,
            depots_by_id=depots_by_id,
        )

        zp = item["perception"]
        if not item["road_accessible"]:
            fallback_rationale = (
                f"All arterial approaches to {item['zone_name']} are severed by SAR flood inundation "
                f"(isolation {item['access_isolation']}/100). With {zp['person_count']} stranded civilians "
                f"and {zp['destroyed_count']} destroyed structures detected, deploy {', '.join(units)} "
                f"from {depot_name} immediately."
            )
        else:
            eta_label = f"{item['route_eta_min']:.1f} min" if item["route_eta_min"] is not None else "verified"
            fallback_rationale = (
                f"Safe Dijkstra detour verified (ETA {eta_label} from {depot_name}) with life risk "
                f"{item['life_risk']}/100 and structural damage {item['structural_damage']}/100. "
                f"Dispatch {', '.join(units)} for medical triage and corridor clearance."
            )

        staged_orders.append(
            {
                "zone_id": item["zone_id"],
                "zone_name": item["zone_name"],
                "priority_score": item["priority_score"],
                "score_breakdown": {
                    "life_risk": item["life_risk"],
                    "structural_damage": item["structural_damage"],
                    "access_isolation": item["access_isolation"],
                },
                "recommended_units": units,
                "assigned_depot": depot_name,
                "route_eta_min": item["route_eta_min"],
                "access_mode": item["access_mode"],
                "fallback_rationale": fallback_rationale,
            }
        )

    # 3. Synthesize concise explainable rationales & executive brief via ChatGroq (zero-failure fallback)
    llm_input = [
        {
            "zone_id": o["zone_id"],
            "zone_name": o["zone_name"],
            "priority_score": o["priority_score"],
            "score_breakdown": o["score_breakdown"],
            "access_mode": o["access_mode"],
            "route_eta_min": o["route_eta_min"],
            "assigned_depot": o["assigned_depot"],
            "recommended_units": o["recommended_units"],
        }
        for o in staged_orders
    ]
    llm_result = _synthesize_with_groq(
        ranked_payload=llm_input,
        blocked_road_pct=spatial.blocked_road_pct,
        flood_severity=vision.visual_damage_report.flood_severity,
        weather=weather,
    )

    used_llm = llm_result is not None
    llm_model = GROQ_MODEL if used_llm else "deterministic-fallback"
    llm_rationales = llm_result.get("zone_rationales", {}) if llm_result else {}

    dispatch_orders: list[DispatchOrder] = []
    for o in staged_orders:
        rationale = llm_rationales.get(o["zone_id"])
        if not isinstance(rationale, str) or not rationale.strip():
            rationale = o["fallback_rationale"]
        dispatch_orders.append(
            DispatchOrder(
                zone_id=o["zone_id"],
                zone_name=o["zone_name"],
                priority_score=o["priority_score"],
                score_breakdown=o["score_breakdown"],
                recommended_units=o["recommended_units"],
                assigned_depot=o["assigned_depot"],
                route_eta_min=o["route_eta_min"],
                access_mode=o["access_mode"],
                rationale=rationale.strip(),
            )
        )

    top_order = dispatch_orders[0]
    road_zones = [o.zone_id for o in dispatch_orders if o.route_eta_min is not None]
    boat_zones = [o.zone_id for o in dispatch_orders if o.route_eta_min is None]

    weather_clause = _format_weather_clause(weather)
    if llm_result and isinstance(llm_result.get("executive_brief"), str):
        base_brief = llm_result["executive_brief"].strip()
        executive_brief = (
            base_brief
            if ("Velachery/Chennai" in base_brief and "km/h" in base_brief)
            else f"{base_brief} {weather_clause}"
        )
    else:
        boat_clause = f"Boat/air insertion ordered for {', '.join(boat_zones)}" if boat_zones else "All sectors road-reachable"
        road_clause = f"while road detour convoys cover {', '.join(road_zones)}" if road_zones else ""
        executive_brief = (
            f"PRIORITY-1 DISPATCH: {top_order.zone_name} ({top_order.zone_id}) leads triage at "
            f"{top_order.priority_score:.1f}/100 ({spatial.blocked_road_pct:.1f}% road network severed). "
            f"{boat_clause} {road_clause} using conflict-free inventory across D1, D2, and D3. "
            f"{weather_clause}"
        ).strip()

    commander_reasoning = (
        llm_result["commander_reasoning"].strip()
        if llm_result and isinstance(llm_result.get("commander_reasoning"), str) and llm_result["commander_reasoning"].strip()
        else (
            "Computed weighted triage scores (45% life risk, 30% structural damage, 25% access isolation) "
            "and allocated depot fleets in strict priority order with zero double-booking."
        )
    )

    step = AgentStep(
        agent_name="Dispatch Commander",
        role="Weighted Triage & Non-Conflict Resource Arbitrator",
        reasoning=commander_reasoning,
        output_summary=(
            f"Issued {len(dispatch_orders)} ranked orders led by {top_order.zone_id} "
            f"({top_order.priority_score:.1f}/100) via {llm_model}."
        ),
    )

    return {
        "dispatch_orders": dispatch_orders,
        "agent_trace": [*state.get("agent_trace", []), step],
        "executive_brief": executive_brief,
        "used_llm": used_llm,
        "llm_model": llm_model,
    }


def _build_warroom_graph():
    builder = StateGraph(WarRoomState)
    builder.add_node("perception_damage_analyst", _perception_damage_analyst)
    builder.add_node("spatial_access_reasoner", _spatial_access_reasoner)
    builder.add_node("triage_dispatch_commander", _triage_dispatch_commander)

    builder.add_edge(START, "perception_damage_analyst")
    builder.add_edge("perception_damage_analyst", "spatial_access_reasoner")
    builder.add_edge("spatial_access_reasoner", "triage_dispatch_commander")
    builder.add_edge("triage_dispatch_commander", END)
    return builder.compile()


_WARROOM_GRAPH = _build_warroom_graph()


def run_agent_dispatch(vision: VisionResponse, spatial: SpatialResponse) -> DispatchResponse:
    """Run the 3-agent LangGraph War Room and return priority-ranked, conflict-free dispatch orders."""
    seed = _load_seed()
    weather = _fetch_chennai_weather(timeout_s=2.5)
    initial_state: WarRoomState = {
        "vision": vision,
        "spatial": spatial,
        "seed": seed,
        "weather": weather,
        "zone_perception": {},
        "zone_spatial": {},
        "dispatch_orders": [],
        "agent_trace": [],
        "executive_brief": "",
        "used_llm": False,
        "llm_model": "deterministic-fallback",
    }

    final_state = _WARROOM_GRAPH.invoke(initial_state)

    return DispatchResponse(
        agent_trace=final_state["agent_trace"],
        dispatch_orders=final_state["dispatch_orders"],
        executive_brief=final_state["executive_brief"],
        used_llm=final_state["used_llm"],
        llm_model=final_state["llm_model"],
    )
