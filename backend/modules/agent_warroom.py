"""3-Agent LangGraph War Room for deterministic flood triage, Groq synthesis, and NavIC dispatch."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from pydantic import JsonValue

from schemas import (
    AgentStep,
    DetectionRecord,
    DispatchOrder,
    DispatchResponse,
    JsonDict,
    SpatialResponse,
    VisionResponse,
)

logger = logging.getLogger("drishti_ops.warroom")

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_mission.json"
GROQ_MODEL = "openai/gpt-oss-120b"

WEIGHT_LIFE_RISK = 0.45
WEIGHT_STRUCTURAL_DAMAGE = 0.30
WEIGHT_ACCESS_ISOLATION = 0.25

EARTH_RADIUS_KM = 6371.0
WEATHER_TIMEOUT_S = 2.5
WEATHER_TTL_S = 60.0
GROQ_TIMEOUT_S = 12
MIN_SCORE_BOUND = 5.0
MAX_SCORE_BOUND = 100.0
ISOLATED_BASE_SCORE = 92.0
ROAD_MAX_ISOLATION = 78.0
ROAD_MIN_ISOLATION = 12.0

OPEN_METEO_CHENNAI_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=12.9815&longitude=80.2180"
    "&current=precipitation,rain,wind_speed_10m,surface_pressure"
)

_DEPOT_NAVIC_TAGS: dict[str, str] = {
    "D1": "D1-GUINDY",
    "D2": "D2-VELACHERY",
    "D3": "D3-ADYAR",
    "GUINDY": "D1-GUINDY",
    "VELACHERY": "D2-VELACHERY",
    "ADYAR": "D3-ADYAR",
}


class ZonePerceptionMetrics(TypedDict):
    """Normalized per-zone life risk and structural damage metrics from Node 1."""

    zone_id: str
    zone_name: str
    life_risk: float
    structural_damage: float
    person_count: int
    vehicle_count: int
    destroyed_count: int
    damaged_count: int
    road_blocked_det_count: int
    critical_count: int
    high_count: int
    total_detections: int
    population_at_risk: int
    vulnerable_ratio: float
    water_depth_m: float


class ZoneSpatialMetrics(TypedDict):
    """Per-zone road isolation and ranked depot proximity metrics from Node 2."""

    zone_id: str
    zone_name: str
    road_accessible: bool
    route_eta_min: float | None
    access_isolation: float
    access_mode: str
    preferred_depot_id: str | None
    ranked_depot_ids: list[str]


class WeatherTelemetry(TypedDict):
    """Meteorological telemetry snapshot for Velachery/Chennai."""

    is_live: bool
    source: str
    precipitation_mm: float
    rain_mm: float
    wind_speed_kmh: float
    surface_pressure_hpa: float


class GroqSynthesisPayload(TypedDict, total=False):
    """Optional structured rationale synthesis returned by ChatGroq."""

    executive_brief: str
    zone_rationales: dict[str, str]
    commander_reasoning: str


class WarRoomState(TypedDict):
    """Typed state dictionary shared across the 3-node LangGraph War Room."""

    vision: VisionResponse
    spatial: SpatialResponse
    seed: dict[str, JsonValue]
    weather: WeatherTelemetry
    zone_perception: dict[str, ZonePerceptionMetrics]
    zone_spatial: dict[str, ZoneSpatialMetrics]
    dispatch_orders: list[DispatchOrder]
    agent_trace: list[AgentStep]
    executive_brief: str
    used_llm: bool
    llm_model: str


_WEATHER_CACHE: tuple[float, WeatherTelemetry] | None = None


def _fetch_chennai_weather(timeout_s: float = WEATHER_TIMEOUT_S) -> WeatherTelemetry:
    """Fetch live Velachery/Chennai weather from Open-Meteo with TTL memoization and fallback.

    Args:
        timeout_s: HTTP socket timeout in seconds.

    Returns:
        WeatherTelemetry dictionary (live or deterministic offline fallback).
    """
    global _WEATHER_CACHE
    now = time.monotonic()
    if _WEATHER_CACHE is not None and (now - _WEATHER_CACHE[0]) < WEATHER_TTL_S:
        return _WEATHER_CACHE[1]

    fallback: WeatherTelemetry = {
        "is_live": False,
        "source": "offline-fallback",
        "precipitation_mm": 18.4,
        "rain_mm": 18.4,
        "wind_speed_kmh": 42.0,
        "surface_pressure_hpa": 1001.2,
    }
    if os.getenv("DRISHTI_OFFLINE_MODE", "").strip() == "1":
        return fallback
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
        current = data.get("current") if isinstance(data, dict) else None
        if not isinstance(current, dict):
            _WEATHER_CACHE = (now, fallback)
            return fallback

        live_weather: WeatherTelemetry = {
            "is_live": True,
            "source": "open-meteo-live",
            "precipitation_mm": round(float(current.get("precipitation", 0.0)), 1),
            "rain_mm": round(float(current.get("rain", 0.0)), 1),
            "wind_speed_kmh": round(float(current.get("wind_speed_10m", 0.0)), 1),
            "surface_pressure_hpa": round(float(current.get("surface_pressure", 1008.0)), 1),
        }
        _WEATHER_CACHE = (now, live_weather)
        return live_weather
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        logger.debug("Open-Meteo weather fell back to offline telemetry: %s", type(exc).__name__)
        _WEATHER_CACHE = (now, fallback)
        return fallback


def _format_weather_clause(weather: WeatherTelemetry) -> str:
    """Format meteorological telemetry summary for the Incident Commander brief.

    Args:
        weather: Live or offline Chennai weather snapshot.

    Returns:
        Formatted one-sentence meteorological summary string.
    """
    tag = "Live Met" if weather["is_live"] else "Met Telemetry (Offline)"
    return (
        f"{tag} [Velachery/Chennai]: {weather['precipitation_mm']:.1f} mm/h precip, "
        f"{weather['wind_speed_kmh']:.1f} km/h wind, {weather['surface_pressure_hpa']:.1f} hPa."
    )


@lru_cache(maxsize=1)
def _load_seed() -> dict[str, JsonValue]:
    """Load and memoize the static crisis seed configuration.

    Returns:
        Parsed JSON dictionary for the Chennai crisis scenario.
    """
    with SEED_PATH.open("r", encoding="utf-8") as file_handle:
        data: dict[str, JsonValue] = json.load(file_handle)
        return data


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS-84 coordinates.

    Args:
        lat1: Origin latitude in degrees.
        lon1: Origin longitude in degrees.
        lat2: Destination latitude in degrees.
        lon2: Destination longitude in degrees.

    Returns:
        Geodesic distance in kilometers.
    """
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    hav = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(hav), math.sqrt(max(0.0, 1.0 - hav)))


def _is_zone_road_accessible(zone_entry: JsonDict) -> bool:
    """Determine whether an affected zone retains a passable ground road route.

    Args:
        zone_entry: Affected zone dictionary from SpatialResponse.

    Returns:
        True if accessible via ground road detour; False if boat/air only.
    """
    if "road_accessible" in zone_entry:
        return bool(zone_entry["road_accessible"])
    if "accessible" in zone_entry:
        return bool(zone_entry["accessible"])
    return zone_entry.get("route_eta_min") is not None


def _extract_preferred_depot_id(
    zone_entry: JsonDict,
    depots_by_id: dict[str, dict[str, JsonValue]],
) -> str | None:
    """Extract the A*-assigned depot identifier for a zone if valid.

    Args:
        zone_entry: Affected zone dictionary.
        depots_by_id: Lookup table of valid depot IDs.

    Returns:
        Valid depot ID string or None.
    """
    for key in ("assigned_depot", "nearest_depot", "depot_id", "best_depot"):
        val = zone_entry.get(key)
        if isinstance(val, str) and val in depots_by_id:
            return val
    return None


def _strip_json_fences(text: str) -> str:
    """Extract raw JSON object substring from optional Markdown code fences.

    Args:
        text: Raw LLM output string.

    Returns:
        Cleaned JSON string ready for json.loads.
    """
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return cleaned[start_idx : end_idx + 1]
    return cleaned


def build_navic_emergency_packet(
    zone_id: str,
    zone_name: str,
    lat: float,
    lon: float,
    priority_score: float,
    access_mode: str,
    assigned_depot: str,
) -> str:
    """Build an ISRO DMSP / NavIC (IRNSS) L5/S-band NMEA emergency alert packet with XOR checksum.

    Args:
        zone_id: Sector identifier (e.g. Z3).
        zone_name: Human-readable sector name.
        lat: Target WGS-84 latitude in degrees.
        lon: Target WGS-84 longitude in degrees.
        priority_score: Deterministic triage score in [0, 100].
        access_mode: Access classification (boat_air_only or road_detour_convoy).
        assigned_depot: Assigned emergency response depot name or ID.

    Returns:
        Checksummed NMEA-style `$IRNSS,DMSP,...*XX` broadcast string.
    """
    zone_code = re.sub(r"[^A-Z0-9]", "", zone_id.upper()) or "Z0"
    sector_tokens = re.findall(r"[A-Za-z0-9]+", zone_name.upper())
    sector_tag = (sector_tokens[0] if sector_tokens else "SECTOR")[:14]

    lat_str = f"{abs(lat):07.4f}{'N' if lat >= 0 else 'S'}"
    lon_str = f"{abs(lon):08.4f}{'E' if lon >= 0 else 'W'}"
    prio_str = f"PRIO-{float(priority_score):.1f}"

    mode_lower = (access_mode or "").lower()
    mode_tag = "BOAT-AIR" if ("boat" in mode_lower or "air" in mode_lower) else "ROAD-DETOUR"

    depot_upper = (assigned_depot or "").upper()
    depot_tag: str | None = None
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


def _score_single_zone_perception(
    zone: dict[str, JsonValue],
    zdets: list[DetectionRecord],
    water_depth: float,
    gemini_life_boost: float,
    gemini_struct_boost: float,
    hazard_bonus: float,
) -> ZonePerceptionMetrics:
    """Compute normalized life_risk and structural_damage for a single crisis zone.

    Args:
        zone: Seed zone metadata dictionary.
        zdets: Georeferenced detections falling inside the zone.
        water_depth: Estimated SAR flood water depth in meters.
        gemini_life_boost: Severity boost derived from VisualDamageReport.
        gemini_struct_boost: Structural boost derived from VisualDamageReport.
        hazard_bonus: Hazard count bonus derived from VisualDamageReport.

    Returns:
        Populated ZonePerceptionMetrics dictionary.
    """
    zid = str(zone["id"])
    persons = [d for d in zdets if d.object_class == "person"]
    vehicles = [d for d in zdets if d.object_class == "vehicle"]
    destroyed = [d for d in zdets if d.object_class == "building_destroyed"]
    damaged = [d for d in zdets if d.object_class == "building_damaged"]
    road_blocked = [d for d in zdets if d.object_class == "road_blocked"]

    critical_count = sum(1 for d in zdets if d.severity == "critical")
    high_count = sum(1 for d in zdets if d.severity == "high")

    pop = float(zone.get("population_at_risk", 0))  # type: ignore[arg-type]
    vuln = float(zone.get("vulnerable_ratio", 0.2))  # type: ignore[arg-type]

    pop_component = min(32.0, (pop / 6000.0) * 32.0)
    vuln_component = min(20.0, vuln * 50.0)
    person_component = sum(
        20.0 + (8.0 if d.severity == "critical" else 4.0 if d.severity == "high" else 0.0)
        for d in persons
    )
    vehicle_component = len(vehicles) * 5.0
    life_risk = round(
        min(
            MAX_SCORE_BOUND,
            max(
                MIN_SCORE_BOUND,
                pop_component
                + vuln_component
                + person_component
                + vehicle_component
                + (gemini_life_boost if (persons or water_depth > 0.0) else 2.0),
            ),
        ),
        1,
    )

    struct_raw = (
        len(destroyed) * 44.0
        + len(damaged) * 24.0
        + len(road_blocked) * 16.0
        + critical_count * 6.0
        + high_count * 3.0
        + water_depth * 6.5
        + (gemini_struct_boost + hazard_bonus if (destroyed or damaged or road_blocked) else 2.0)
    )
    structural_damage = round(min(MAX_SCORE_BOUND, max(MIN_SCORE_BOUND, struct_raw)), 1)

    return {
        "zone_id": zid,
        "zone_name": str(zone["name"]),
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


def _perception_damage_analyst(state: WarRoomState) -> dict[str, object]:
    """Node 1: Fuse UAV detections and Gemini VisualDamageReport into zone risk scores.

    Args:
        state: Current LangGraph WarRoomState.

    Returns:
        Partial state update with zone_perception and appended AgentStep.
    """
    vision = state["vision"]
    seed = state["seed"]

    raw_zones = seed.get("zones", [])
    zones = [z for z in raw_zones if isinstance(z, dict)] if isinstance(raw_zones, list) else []

    sar_depth_by_zone: dict[str, float] = {}
    raw_polys = seed.get("sar_flood_polygons", [])
    if isinstance(raw_polys, list):
        for poly in raw_polys:
            if isinstance(poly, dict) and isinstance(poly.get("zone_id"), str):
                zid_key = str(poly["zone_id"])
                depth_val = float(poly.get("water_depth_est_m", 0.0))  # type: ignore[arg-type]
                sar_depth_by_zone[zid_key] = max(sar_depth_by_zone.get(zid_key, 0.0), depth_val)

    det_by_zone: dict[str, list[DetectionRecord]] = {str(z["id"]): [] for z in zones}
    for det in vision.detections:
        det_by_zone.setdefault(det.zone_id, []).append(det)

    vdr = vision.visual_damage_report
    severity_text = (vdr.flood_severity or "").lower()
    if any(k in severity_text for k in ("critical", "extreme", "severe")):
        gemini_life_boost, gemini_struct_boost = 9.0, 7.0
    elif "high" in severity_text:
        gemini_life_boost, gemini_struct_boost = 6.0, 5.0
    else:
        gemini_life_boost, gemini_struct_boost = 3.0, 2.0

    hazard_bonus = min(6.0, len(vdr.visible_hazards) * 1.5)

    zone_perception: dict[str, ZonePerceptionMetrics] = {
        str(z["id"]): _score_single_zone_perception(
            zone=z,
            zdets=det_by_zone.get(str(z["id"]), []),
            water_depth=sar_depth_by_zone.get(str(z["id"]), 0.0),
            gemini_life_boost=gemini_life_boost,
            gemini_struct_boost=gemini_struct_boost,
            hazard_bonus=hazard_bonus,
        )
        for z in zones
    }

    ranked = sorted(
        zone_perception.values(),
        key=lambda item: item["life_risk"] + item["structural_damage"],
        reverse=True,
    )
    top = ranked[0] if ranked else None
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
    return {"zone_perception": zone_perception, "agent_trace": [*state["agent_trace"], step]}


def _spatial_access_reasoner(state: WarRoomState) -> dict[str, object]:
    """Node 2: Score road isolation and depot reachability from SAR severing & A* ETAs.

    Args:
        state: Current LangGraph WarRoomState.

    Returns:
        Partial state update with zone_spatial and appended AgentStep.
    """
    spatial = state["spatial"]
    seed = state["seed"]
    zone_perception = state["zone_perception"]

    raw_zones = seed.get("zones", [])
    raw_depots = seed.get("depots", [])
    zones_by_id = {
        str(z["id"]): z for z in (raw_zones if isinstance(raw_zones, list) else []) if isinstance(z, dict)
    }
    depots = [d for d in (raw_depots if isinstance(raw_depots, list) else []) if isinstance(d, dict)]
    depots_by_id = {str(d["id"]): d for d in depots}

    affected_by_id: dict[str, JsonDict] = {
        str(az["zone_id"]): az
        for az in spatial.affected_zones
        if isinstance(az.get("zone_id"), str)
    }

    zone_spatial: dict[str, ZoneSpatialMetrics] = {}
    isolated_zones: list[str] = []
    accessible_zones: list[str] = []

    for zid, zmeta in zones_by_id.items():
        az: JsonDict = affected_by_id.get(zid, {"zone_id": zid, "zone_name": zmeta["name"]})
        road_accessible = _is_zone_road_accessible(az)
        raw_eta = az.get("route_eta_min")
        route_eta_min = round(float(raw_eta), 1) if isinstance(raw_eta, (int, float)) else None
        preferred_depot_id = _extract_preferred_depot_id(az, depots_by_id)

        z_lat = float(zmeta["center_lat"])  # type: ignore[arg-type]
        z_lon = float(zmeta["center_lon"])  # type: ignore[arg-type]
        depots_by_dist = sorted(
            depots,
            key=lambda d: _haversine_km(
                z_lat, z_lon, float(d["lat"]), float(d["lon"])  # type: ignore[arg-type]
            ),
        )
        nearest_depot_ids = [str(d["id"]) for d in depots_by_dist]
        if preferred_depot_id and preferred_depot_id in nearest_depot_ids:
            nearest_depot_ids.remove(preferred_depot_id)
            nearest_depot_ids.insert(0, preferred_depot_id)
        elif nearest_depot_ids:
            preferred_depot_id = nearest_depot_ids[0]

        zp = zone_perception.get(zid)
        has_local_block = (zp["road_blocked_det_count"] > 0) if zp else False
        water_depth = zp["water_depth_m"] if zp else 0.0

        if not road_accessible:
            isolated_zones.append(f"{zid} ({zmeta['name']})")
            access_isolation = round(
                min(MAX_SCORE_BOUND, ISOLATED_BASE_SCORE + min(8.0, spatial.blocked_road_pct * 0.25)),
                1,
            )
            access_mode = "boat_air_only"
        else:
            accessible_zones.append(f"{zid} (ETA {route_eta_min}m)")
            eta_factor = (route_eta_min if route_eta_min is not None else 4.0) * 3.2
            raw_iso = (
                15.0
                + eta_factor
                + spatial.blocked_road_pct * 0.35
                + (10.0 if has_local_block else 0.0)
                + water_depth * 4.5
            )
            access_isolation = round(min(ROAD_MAX_ISOLATION, max(ROAD_MIN_ISOLATION, raw_iso)), 1)
            access_mode = "road_detour_convoy"

        zone_spatial[zid] = {
            "zone_id": zid,
            "zone_name": str(az.get("zone_name", zmeta["name"])),
            "road_accessible": road_accessible,
            "route_eta_min": route_eta_min,
            "access_isolation": access_isolation,
            "access_mode": access_mode,
            "preferred_depot_id": preferred_depot_id,
            "ranked_depot_ids": nearest_depot_ids,
        }

    step = AgentStep(
        agent_name="Spatial Reasoner",
        role="SAR Inundation & A* Access Planner",
        reasoning=(
            f"Evaluated SAR flood-severed road network ({spatial.blocked_road_pct:.1f}% edges severed) "
            f"across {len(zone_spatial)} zones. Classified road-cut sectors for watercraft/drone insertion "
            f"and verified safe A* detours from depots D1, D2, and D3."
        ),
        output_summary=(
            f"Boat/Air Only: {', '.join(isolated_zones) or 'None'}. "
            f"Road Detour Verified: {', '.join(accessible_zones) or 'None'}."
        ),
    )
    return {"zone_spatial": zone_spatial, "agent_trace": [*state["agent_trace"], step]}


def _allocate_boat_air_units(
    priority_score: float,
    ranked_depot_ids: list[str],
    inventory: dict[str, dict[str, int]],
    depots_by_id: dict[str, dict[str, JsonValue]],
) -> tuple[str, list[str]]:
    """Allocate watercraft, supply drones, and swift-water squads for an isolated sector.

    Args:
        priority_score: Zone priority score.
        ranked_depot_ids: Depot IDs ordered by proximity.
        inventory: Mutable remaining fleet counts per depot.
        depots_by_id: Depot metadata lookup.

    Returns:
        Tuple of (assigned_depot_name, recommended_unit_labels).
    """
    allocated: list[str] = []
    boat_depots = sorted(
        ranked_depot_ids,
        key=lambda did: (-inventory[did].get("rescue_boats", 0), ranked_depot_ids.index(did)),
    )
    primary_depot = boat_depots[0]
    inv = inventory[primary_depot]

    for key, wanted, singular, plural in (
        ("rescue_boats", 3 if priority_score >= 75.0 else 2, "Rescue Boat", "Rescue Boats"),
        ("supply_drones", 2 if priority_score >= 75.0 else 1, "Supply Drone", "Supply Drones"),
        ("ndrf_squads", 1, "NDRF Swift-Water Squad", "NDRF Swift-Water Squads"),
    ):
        taken = min(wanted, inv.get(key, 0))
        if taken > 0:
            inv[key] -= taken
            allocated.append(f"{taken}x {singular if taken == 1 else plural} ({primary_depot})")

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

    return str(depots_by_id[primary_depot]["name"]), allocated


def _allocate_units_for_zone(
    priority_score: float,
    road_accessible: bool,
    ranked_depot_ids: list[str],
    water_depth_m: float,
    inventory: dict[str, dict[str, int]],
    depots_by_id: dict[str, dict[str, JsonValue]],
) -> tuple[str, list[str]]:
    """Allocate real depot inventory to a zone without double-booking across sectors.

    Args:
        priority_score: Zone priority score in [0, 100].
        road_accessible: Whether ground road detour is available.
        ranked_depot_ids: Candidate depot IDs ranked by proximity/preference.
        water_depth_m: Estimated flood depth in meters.
        inventory: Mutable remaining depot unit counts.
        depots_by_id: Static depot metadata dictionary.

    Returns:
        Tuple of (assigned_depot_name, list of formatted unit strings).
    """
    if not road_accessible:
        return _allocate_boat_air_units(priority_score, ranked_depot_ids, inventory, depots_by_id)

    allocated: list[str] = []
    primary_depot = ranked_depot_ids[0]
    for did in ranked_depot_ids:
        if inventory[did].get("ambulances", 0) > 0 or inventory[did].get("ndrf_squads", 0) > 0:
            primary_depot = did
            break

    inv = inventory[primary_depot]
    amb_taken = min(2 if priority_score >= 55.0 else 1, inv.get("ambulances", 0))
    if amb_taken > 0:
        inv["ambulances"] -= amb_taken
        allocated.append(f"{amb_taken}x {'Ambulance' if amb_taken == 1 else 'Ambulances'} ({primary_depot})")

    squad_taken = min(2 if priority_score >= 70.0 else 1, inv.get("ndrf_squads", 0))
    if squad_taken > 0:
        inv["ndrf_squads"] -= squad_taken
        allocated.append(f"{squad_taken}x {'NDRF Squad' if squad_taken == 1 else 'NDRF Squads'} ({primary_depot})")

    if water_depth_m >= 1.0 and inv.get("rescue_boats", 0) > 0:
        inv["rescue_boats"] -= 1
        allocated.append(f"1x Rescue Boat ({primary_depot})")
    elif inv.get("supply_drones", 0) > 0:
        inv["supply_drones"] -= 1
        allocated.append(f"1x Supply Drone ({primary_depot})")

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

    return str(depots_by_id[primary_depot]["name"]), allocated


def _synthesize_with_groq(
    ranked_payload: list[dict[str, object]],
    blocked_road_pct: float,
    flood_severity: str,
    weather: WeatherTelemetry,
) -> GroqSynthesisPayload | None:
    """Invoke ChatGroq (openai/gpt-oss-120b) for explainable rationales with safe fallback.

    Args:
        ranked_payload: Deterministic ranked zone summaries.
        blocked_road_pct: Percentage of severed road segments.
        flood_severity: Gemini or deterministic flood severity string.
        weather: Velachery/Chennai weather telemetry.

    Returns:
        Parsed GroqSynthesisPayload dictionary or None when offline/unavailable.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None

    try:
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=GROQ_MODEL,
            api_key=api_key,
            temperature=0.1,
            timeout=GROQ_TIMEOUT_S,
            max_retries=1,
        )
        system_prompt = (
            "You are the ISRO DMSP Drishti-Ops Incident Commander. "
            "Given deterministic zone triage scores, access modes, live Chennai weather telemetry, "
            "and conflict-free depot allocations, return ONLY valid JSON with keys:\n"
            '  "executive_brief": string (2-3 crisp operational sentences weaving in Chennai weather),\n'
            '  "zone_rationales": { "<zone_id>": string (1-2 crisp sentences citing score drivers) },\n'
            '  "commander_reasoning": string (1-2 concise sentences summarizing triage arbitration).\n'
            "Do NOT alter any numbers, scores, depot names, or unit counts. Output raw JSON only."
        )
        user_payload = {
            "blocked_road_pct": blocked_road_pct,
            "gemini_flood_severity": flood_severity,
            "chennai_weather": weather,
            "ranked_zones": ranked_payload,
        }
        response = llm.invoke([("system", system_prompt), ("human", json.dumps(user_payload))])
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = json.loads(_strip_json_fences(content))

        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("executive_brief"), str)
            and isinstance(parsed.get("zone_rationales"), dict)
            and parsed["executive_brief"].strip()
        ):
            rationales = {
                str(k): str(v) for k, v in parsed["zone_rationales"].items() if isinstance(v, str)
            }
            result: GroqSynthesisPayload = {
                "executive_brief": parsed["executive_brief"].strip(),
                "zone_rationales": rationales,
            }
            if isinstance(parsed.get("commander_reasoning"), str):
                result["commander_reasoning"] = parsed["commander_reasoning"].strip()
            return result
    except (ImportError, ValueError, KeyError, OSError, RuntimeError) as exc:
        logger.warning(
            "Groq synthesis unavailable (%s); using deterministic war-room fallback.",
            type(exc).__name__,
        )

    return None


def _compose_executive_brief(
    llm_result: GroqSynthesisPayload | None,
    dispatch_orders: list[DispatchOrder],
    blocked_road_pct: float,
    weather: WeatherTelemetry,
) -> str:
    """Compose the Incident Commander executive brief weaving in Chennai weather telemetry.

    Args:
        llm_result: Optional Groq synthesis dictionary.
        dispatch_orders: Ranked conflict-free dispatch orders.
        blocked_road_pct: Percentage of road network severed.
        weather: Chennai meteorological snapshot.

    Returns:
        Formatted executive brief string.
    """
    weather_clause = _format_weather_clause(weather)
    if llm_result and llm_result.get("executive_brief"):
        base_brief = llm_result["executive_brief"]
        if "Velachery/Chennai" in base_brief and "km/h" in base_brief:
            return base_brief
        return f"{base_brief} {weather_clause}"

    top_order = dispatch_orders[0]
    road_zones = [o.zone_id for o in dispatch_orders if o.route_eta_min is not None]
    boat_zones = [o.zone_id for o in dispatch_orders if o.route_eta_min is None]
    boat_clause = (
        f"Boat/air insertion ordered for {', '.join(boat_zones)}"
        if boat_zones
        else "All sectors road-reachable"
    )
    road_clause = f"while A* road detour convoys cover {', '.join(road_zones)}" if road_zones else ""
    return (
        f"PRIORITY-1 DISPATCH: {top_order.zone_name} ({top_order.zone_id}) leads triage at "
        f"{top_order.priority_score:.1f}/100 ({blocked_road_pct:.1f}% road network severed). "
        f"{boat_clause} {road_clause} using conflict-free inventory across D1, D2, and D3. "
        f"{weather_clause}"
    ).strip()


def _triage_dispatch_commander(state: WarRoomState) -> dict[str, object]:
    """Node 3: Compute deterministic 45/30/25 scores, allocate fleets, and synthesize brief.

    Args:
        state: Current LangGraph WarRoomState.

    Returns:
        Partial state update with dispatch_orders, executive_brief, and final AgentStep.
    """
    vision = state["vision"]
    spatial = state["spatial"]
    seed = state["seed"]
    weather = state["weather"]
    zone_perception = state["zone_perception"]
    zone_spatial = state["zone_spatial"]

    raw_depots = seed.get("depots", [])
    depots = [d for d in (raw_depots if isinstance(raw_depots, list) else []) if isinstance(d, dict)]
    depots_by_id = {str(d["id"]): d for d in depots}
    remaining_inventory: dict[str, dict[str, int]] = {
        str(d["id"]): {
            str(k): int(v)
            for k, v in (d["units"].items() if isinstance(d.get("units"), dict) else ())  # type: ignore[union-attr]
            if isinstance(v, (int, float))
        }
        for d in depots
    }

    scored_zones = sorted(
        (
            (
                round(
                    WEIGHT_LIFE_RISK * zp["life_risk"]
                    + WEIGHT_STRUCTURAL_DAMAGE * zp["structural_damage"]
                    + WEIGHT_ACCESS_ISOLATION * zone_spatial[zid]["access_isolation"],
                    1,
                ),
                zid,
                zp,
                zone_spatial[zid],
            )
            for zid, zp in zone_perception.items()
        ),
        key=lambda entry: entry[0],
        reverse=True,
    )

    staged: list[tuple[DispatchOrder, str]] = []
    llm_input: list[dict[str, object]] = []

    for priority_score, zid, zp, zs in scored_zones:
        depot_name, units = _allocate_units_for_zone(
            priority_score=priority_score,
            road_accessible=zs["road_accessible"],
            ranked_depot_ids=zs["ranked_depot_ids"],
            water_depth_m=zp["water_depth_m"],
            inventory=remaining_inventory,
            depots_by_id=depots_by_id,
        )
        if not zs["road_accessible"]:
            fallback_rationale = (
                f"All arterial approaches to {zs['zone_name']} are severed by SAR flood inundation "
                f"(isolation {zs['access_isolation']}/100). With {zp['person_count']} stranded civilians "
                f"and {zp['destroyed_count']} destroyed structures detected, deploy {', '.join(units)} "
                f"from {depot_name} immediately."
            )
        else:
            eta_str = f"{zs['route_eta_min']:.1f} min" if zs["route_eta_min"] is not None else "verified"
            fallback_rationale = (
                f"Safe A* detour verified (ETA {eta_str} from {depot_name}) with life risk "
                f"{zp['life_risk']}/100 and structural damage {zp['structural_damage']}/100. "
                f"Dispatch {', '.join(units)} for medical triage and corridor clearance."
            )

        breakdown: JsonDict = {
            "life_risk": zp["life_risk"],
            "structural_damage": zp["structural_damage"],
            "access_isolation": zs["access_isolation"],
        }
        base_order = DispatchOrder(
            zone_id=zid,
            zone_name=zs["zone_name"],
            priority_score=priority_score,
            score_breakdown=breakdown,
            recommended_units=units,
            assigned_depot=depot_name,
            route_eta_min=zs["route_eta_min"],
            access_mode=zs["access_mode"],
            rationale=fallback_rationale,
        )
        staged.append((base_order, fallback_rationale))
        llm_input.append(
            {
                "zone_id": zid,
                "zone_name": zs["zone_name"],
                "priority_score": priority_score,
                "score_breakdown": breakdown,
                "access_mode": zs["access_mode"],
                "route_eta_min": zs["route_eta_min"],
                "assigned_depot": depot_name,
                "recommended_units": units,
            }
        )

    llm_result = _synthesize_with_groq(
        ranked_payload=llm_input,
        blocked_road_pct=spatial.blocked_road_pct,
        flood_severity=vision.visual_damage_report.flood_severity,
        weather=weather,
    )
    used_llm = llm_result is not None
    llm_model = GROQ_MODEL if used_llm else "deterministic-fallback"
    llm_rationales = llm_result.get("zone_rationales", {}) if llm_result else {}

    dispatch_orders = [
        order.model_copy(
            update={"rationale": (llm_rationales.get(order.zone_id) or fallback).strip()}
        )
        for order, fallback in staged
    ]

    executive_brief = _compose_executive_brief(
        llm_result=llm_result,
        dispatch_orders=dispatch_orders,
        blocked_road_pct=spatial.blocked_road_pct,
        weather=weather,
    )
    commander_reasoning = (
        llm_result.get("commander_reasoning")
        if llm_result and llm_result.get("commander_reasoning")
        else (
            "Computed weighted triage scores (45% life risk, 30% structural damage, 25% access isolation) "
            "and allocated depot fleets in strict priority order with zero double-booking."
        )
    )
    top_order = dispatch_orders[0]
    step = AgentStep(
        agent_name="Dispatch Commander",
        role="Weighted Triage & Non-Conflict Resource Arbitrator",
        reasoning=str(commander_reasoning),
        output_summary=(
            f"Issued {len(dispatch_orders)} ranked orders led by {top_order.zone_id} "
            f"({top_order.priority_score:.1f}/100) via {llm_model}."
        ),
    )

    return {
        "dispatch_orders": dispatch_orders,
        "agent_trace": [*state["agent_trace"], step],
        "executive_brief": executive_brief,
        "used_llm": used_llm,
        "llm_model": llm_model,
    }


@lru_cache(maxsize=1)
def _get_warroom_graph() -> object:
    """Compile and memoize the 3-node LangGraph War Room state machine lazily.

    Returns:
        Compiled LangGraph Pregel state graph ready for .invoke().
    """
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(WarRoomState)
    builder.add_node("perception_damage_analyst", _perception_damage_analyst)
    builder.add_node("spatial_access_reasoner", _spatial_access_reasoner)
    builder.add_node("triage_dispatch_commander", _triage_dispatch_commander)

    builder.add_edge(START, "perception_damage_analyst")
    builder.add_edge("perception_damage_analyst", "spatial_access_reasoner")
    builder.add_edge("spatial_access_reasoner", "triage_dispatch_commander")
    builder.add_edge("triage_dispatch_commander", END)
    return builder.compile()


def run_agent_dispatch(vision: VisionResponse, spatial: SpatialResponse) -> DispatchResponse:
    """Execute the 3-agent LangGraph War Room and return conflict-free dispatch orders.

    Args:
        vision: Georeferenced UAV detections and damage verification report.
        spatial: Sentinel-1 SAR inundation polygons and A* detour analysis.

    Returns:
        DispatchResponse with ranked orders, reasoning trace, and executive brief.
    """
    initial_state: WarRoomState = {
        "vision": vision,
        "spatial": spatial,
        "seed": _load_seed(),
        "weather": _fetch_chennai_weather(timeout_s=WEATHER_TIMEOUT_S),
        "zone_perception": {},
        "zone_spatial": {},
        "dispatch_orders": [],
        "agent_trace": [],
        "executive_brief": "",
        "used_llm": False,
        "llm_model": "deterministic-fallback",
    }

    compiled_graph = _get_warroom_graph()
    final_state: WarRoomState = compiled_graph.invoke(initial_state)  # type: ignore[attr-defined]

    return DispatchResponse(
        agent_trace=final_state["agent_trace"],
        dispatch_orders=final_state["dispatch_orders"],
        executive_brief=final_state["executive_brief"],
        used_llm=final_state["used_llm"],
        llm_model=final_state["llm_model"],
    )
