"""Sentinel-1 C-band SAR Otsu inundation masking, Shapely road severing, and A* tactical routing."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from pydantic import JsonValue
from shapely.geometry import LineString, Point, Polygon

from schemas import DetectionRecord, JsonDict, SpatialResponse

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_mission.json"

SAR_GRID_SIZE = 256
ROAD_BLOCK_BUFFER_DEG = 0.00035
EARTH_RADIUS_KM = 6371.0
KM_PER_DEG_LAT = 111.132
KM_PER_DEG_LON_EQ = 111.320
MINUTES_PER_HOUR = 60.0
METERS_PER_KM = 1000.0
SAR_PRE_MEAN_DB = -9.5
SAR_PRE_STD_DB = 0.75
SAR_POST_NOISE_STD_DB = 0.35
SAR_WATER_SPECKLE_STD_DB = 0.45
SAR_MAX_DROP_SCALE_DB = 15.0
CRITICAL_EVAC_POPULATION = 2000
CRITICAL_EVAC_DETECTIONS = 2
RANDOM_SEED_SAR = 42


@dataclass(frozen=True)
class _PreclassifiedEdge:
    """Cached road edge geometry paired with static SAR intersection metadata."""

    edge_id: str
    u: str
    v: str
    name: str
    length_m: int
    speed_kmh: float
    line: LineString
    intersecting_sar: tuple[str, ...]
    travel_time_min: float


@dataclass(frozen=True)
class _StaticSpatialContext:
    """Immutable memoized spatial graph, SAR polygons, and emergency facilities."""

    nodes_by_id: dict[str, dict[str, JsonValue]]
    zones: tuple[dict[str, JsonValue], ...]
    depots: tuple[dict[str, JsonValue], ...]
    boat_depot: dict[str, JsonValue]
    sar_features: tuple[JsonDict, ...]
    preclassified_edges: tuple[_PreclassifiedEdge, ...]
    base_graph: nx.Graph
    baseline_reachable: frozenset[str]
    facilities: tuple[JsonDict, ...]
    max_speed_kmh: float


@lru_cache(maxsize=1)
def _load_seed() -> dict[str, JsonValue]:
    """Load and memoize the static crisis seed mission JSON.

    Returns:
        Parsed JSON dictionary for the Velachery-Adyar flood scenario.
    """
    with SEED_PATH.open("r", encoding="utf-8") as file_handle:
        data: dict[str, JsonValue] = json.load(file_handle)
        return data


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle geodesic distance in kilometers between two coordinates.

    Args:
        lat1: Origin latitude in degrees.
        lon1: Origin longitude in degrees.
        lat2: Destination latitude in degrees.
        lon2: Destination longitude in degrees.

    Returns:
        Geodesic distance in kilometers.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    hav = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(hav), math.sqrt(max(0.0, 1.0 - hav)))


def _lonlat_to_pixel(
    lon: float,
    lat: float,
    bbox: dict[str, float],
    width: int,
    height: int,
) -> tuple[int, int]:
    """Map WGS-84 (lon, lat) coordinates onto 2D SAR raster pixel indices.

    Args:
        lon: Longitude in decimal degrees.
        lat: Latitude in decimal degrees.
        bbox: Bounding box with min_lon, max_lon, min_lat, max_lat.
        width: Raster width in pixels.
        height: Raster height in pixels.

    Returns:
        Clamped (px, py) integer raster coordinates.
    """
    x_norm = (lon - bbox["min_lon"]) / max(bbox["max_lon"] - bbox["min_lon"], 1e-9)
    y_norm = (bbox["max_lat"] - lat) / max(bbox["max_lat"] - bbox["min_lat"], 1e-9)
    px = int(np.clip(round(x_norm * (width - 1)), 0, width - 1))
    py = int(np.clip(round(y_norm * (height - 1)), 0, height - 1))
    return px, py


def _polygon_area_km2(poly: Polygon, mean_lat: float) -> float:
    """Approximate planar area in square kilometers from a degree-space polygon.

    Args:
        poly: Shapely polygon in WGS-84 lon/lat coordinates.
        mean_lat: Reference latitude in degrees for cosine scaling.

    Returns:
        Estimated polygon area in square kilometers.
    """
    km_per_deg_lon = KM_PER_DEG_LON_EQ * math.cos(math.radians(mean_lat))
    return float(poly.area) * KM_PER_DEG_LAT * km_per_deg_lon


def _threshold_sar_grid(
    pre_db: np.ndarray,
    post_db: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply Sentinel-1 log-ratio differencing, Otsu thresholding, and morphology.

    Args:
        pre_db: Pre-flood C-band backscatter grid in dB.
        post_db: Post-flood C-band backscatter grid in dB.

    Returns:
        Tuple of (log_ratio_db grid, binary inundation_mask, otsu_threshold_db).
    """
    pre_linear = np.power(10.0, pre_db / 10.0, dtype=np.float32)
    post_linear = np.power(10.0, post_db / 10.0, dtype=np.float32)
    log_ratio_db = 10.0 * np.log10(
        np.clip(post_linear, 1e-6, None) / np.clip(pre_linear, 1e-6, None)
    )

    drop_mag = np.clip(-log_ratio_db, 0.0, SAR_MAX_DROP_SCALE_DB)
    drop_u8 = np.clip((drop_mag / SAR_MAX_DROP_SCALE_DB) * 255.0, 0, 255).astype(np.uint8)
    otsu_u8, raw_mask = cv2.threshold(drop_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_threshold_db = round(-(float(otsu_u8) / 255.0) * SAR_MAX_DROP_SCALE_DB, 2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    inundation_mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return log_ratio_db, inundation_mask, otsu_threshold_db


def _run_sar_change_detection(
    seed: dict[str, JsonValue],
) -> tuple[list[tuple[str, Polygon]], list[JsonDict]]:
    """Synthesize Sentinel-1 SAR grids and extract Otsu-thresholded flood polygons.

    Args:
        seed: Static crisis seed dictionary.

    Returns:
        Tuple of (Shapely polygon list with IDs, GeoJSON feature dictionaries).
    """
    mission_meta = seed["mission"]
    assert isinstance(mission_meta, dict)
    raw_bbox = mission_meta["bbox"]
    assert isinstance(raw_bbox, dict)
    bbox = {str(k): float(v) for k, v in raw_bbox.items() if isinstance(v, (int, float))}

    grid_size = SAR_GRID_SIZE
    rng = np.random.default_rng(RANDOM_SEED_SAR)

    pre_db = rng.normal(
        loc=SAR_PRE_MEAN_DB, scale=SAR_PRE_STD_DB, size=(grid_size, grid_size)
    ).astype(np.float32)
    post_db = pre_db + rng.normal(
        loc=0.0, scale=SAR_POST_NOISE_STD_DB, size=(grid_size, grid_size)
    ).astype(np.float32)

    raw_polys = seed["sar_flood_polygons"]
    assert isinstance(raw_polys, list)

    poly_masks: list[tuple[dict[str, JsonValue], Polygon, np.ndarray]] = []
    for poly_entry in raw_polys:
        assert isinstance(poly_entry, dict)
        coords_outer = poly_entry["coordinates"]
        assert isinstance(coords_outer, list) and coords_outer
        ring_raw = coords_outer[0]
        assert isinstance(ring_raw, list)
        ring = [(float(pt[0]), float(pt[1])) for pt in ring_raw if isinstance(pt, list)]

        geom = Polygon(ring)
        pts = np.array(
            [_lonlat_to_pixel(lon, lat, bbox, grid_size, grid_size) for lon, lat in ring],
            dtype=np.int32,
        )
        mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)

        drop_db = float(poly_entry["log_ratio_db"])  # type: ignore[arg-type]
        speckle = rng.normal(
            loc=drop_db, scale=SAR_WATER_SPECKLE_STD_DB, size=(grid_size, grid_size)
        ).astype(np.float32)
        post_db = np.where(mask > 0, pre_db + speckle, post_db)
        poly_masks.append((poly_entry, geom, mask))

    log_ratio_db, inundation_mask, otsu_threshold_db = _threshold_sar_grid(pre_db, post_db)

    mean_lat = 0.5 * (bbox["min_lat"] + bbox["max_lat"])
    km_per_deg_lon = KM_PER_DEG_LON_EQ * math.cos(math.radians(mean_lat))
    grid_area_km2 = (
        (bbox["max_lat"] - bbox["min_lat"])
        * KM_PER_DEG_LAT
        * (bbox["max_lon"] - bbox["min_lon"])
        * km_per_deg_lon
    )
    px_area_km2 = grid_area_km2 / float(grid_size * grid_size)

    sar_polygons: list[tuple[str, Polygon]] = []
    sar_features: list[JsonDict] = []

    for poly_data, geom, pmask in poly_masks:
        poly_px = int(np.count_nonzero(pmask > 0))
        flood_px = int(np.count_nonzero((pmask > 0) & (inundation_mask > 0)))
        if poly_px > 0:
            mean_drop = float(np.mean(log_ratio_db[pmask > 0]))
            inundation_pct = round(100.0 * flood_px / poly_px, 1)
            area_km2 = (
                round(flood_px * px_area_km2, 3)
                if flood_px > 0
                else round(_polygon_area_km2(geom, mean_lat), 3)
            )
        else:
            mean_drop = float(poly_data["log_ratio_db"])  # type: ignore[arg-type]
            inundation_pct = 100.0
            area_km2 = round(_polygon_area_km2(geom, mean_lat), 3)

        centroid = geom.centroid
        poly_id = str(poly_data["id"])
        sar_polygons.append((poly_id, geom))
        sar_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": poly_data["coordinates"],
                },
                "properties": {
                    "id": poly_id,
                    "name": poly_data["name"],
                    "zone_id": poly_data["zone_id"],
                    "area_km2": area_km2,
                    "backscatter_drop_db": round(mean_drop, 2),
                    "otsu_threshold": otsu_threshold_db,
                    "pre_backscatter_db": poly_data["pre_backscatter_db"],
                    "post_backscatter_db": poly_data["post_backscatter_db"],
                    "log_ratio_db": poly_data["log_ratio_db"],
                    "water_depth_est_m": poly_data["water_depth_est_m"],
                    "inundation_pixel_pct": inundation_pct,
                    "centroid_lat": round(float(centroid.y), 6),
                    "centroid_lon": round(float(centroid.x), 6),
                },
            }
        )

    return sar_polygons, sar_features


def _reachable_zones(
    graph: nx.Graph,
    zones: tuple[dict[str, JsonValue], ...],
    depots: tuple[dict[str, JsonValue], ...],
) -> set[str]:
    """Identify crisis zones connected by surviving road edges to at least one depot.

    Args:
        graph: Active road NetworkX graph.
        zones: Sequence of crisis zone dictionaries.
        depots: Sequence of emergency response depot dictionaries.

    Returns:
        Set of reachable zone IDs.
    """
    reachable: set[str] = set()
    for zone in zones:
        target = str(zone["node_id"])
        if any(nx.has_path(graph, str(depot["node_id"]), target) for depot in depots):
            reachable.add(str(zone["id"]))
    return reachable


def _build_static_facilities(
    raw_facilities: list[JsonValue],
    depots: tuple[dict[str, JsonValue], ...],
) -> tuple[JsonDict, ...]:
    """Normalize static hospitals, shelters, and response depots into map facility records.

    Args:
        raw_facilities: Raw facility entries from seed configuration.
        depots: Emergency response depot dictionaries.

    Returns:
        Immutable tuple of standardized facility dictionaries.
    """
    facilities: list[JsonDict] = []
    for item in raw_facilities:
        if not isinstance(item, dict):
            continue
        facilities.append(
            {
                "id": item["id"],
                "name": item["name"],
                "type": item["type"],
                "category": item["type"],
                "lat": item["lat"],
                "lon": item["lon"],
                "capacity": item.get("capacity"),
                "node_id": item.get("node_id"),
            }
        )
    for depot in depots:
        facilities.append(
            {
                "id": depot["id"],
                "name": depot["name"],
                "type": "depot",
                "category": "depot",
                "lat": depot["lat"],
                "lon": depot["lon"],
                "units": depot.get("units", {}),
                "node_id": depot.get("node_id"),
            }
        )
    return tuple(facilities)


@lru_cache(maxsize=1)
def _get_static_spatial_context() -> _StaticSpatialContext:
    """Memoize Sentinel-1 SAR Otsu masks, road geometries, base graph, and facilities.

    Returns:
        Cached immutable spatial context for sub-millisecond dynamic rerouting.
    """
    seed = _load_seed()
    sar_polygons, sar_features = _run_sar_change_detection(seed)

    road_net = seed["road_network"]
    assert isinstance(road_net, dict)
    raw_nodes = road_net["nodes"]
    raw_edges = road_net["edges"]
    assert isinstance(raw_nodes, list) and isinstance(raw_edges, list)

    nodes_by_id: dict[str, dict[str, JsonValue]] = {
        str(node["id"]): node for node in raw_nodes if isinstance(node, dict)
    }
    base_graph = nx.Graph()
    for nid, ndata in nodes_by_id.items():
        base_graph.add_node(nid, **ndata)

    preclassified_edges: list[_PreclassifiedEdge] = []
    max_speed_kmh = 40.0

    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        u_id, v_id = str(edge["u"]), str(edge["v"])
        u_node, v_node = nodes_by_id[u_id], nodes_by_id[v_id]
        u_lon, u_lat = float(u_node["lon"]), float(u_node["lat"])  # type: ignore[arg-type]
        v_lon, v_lat = float(v_node["lon"]), float(v_node["lat"])  # type: ignore[arg-type]

        line = LineString([(u_lon, u_lat), (v_lon, v_lat)])
        intersecting_sar = tuple(
            sar_id for sar_id, poly in sar_polygons if line.intersects(poly)
        )
        length_m = int(edge["length_m"])  # type: ignore[arg-type]
        speed_kmh = float(edge["speed_kmh"])  # type: ignore[arg-type]
        max_speed_kmh = max(max_speed_kmh, speed_kmh)
        travel_time_min = (length_m / METERS_PER_KM) / speed_kmh * MINUTES_PER_HOUR

        edge_id = str(edge["id"])
        edge_name = str(edge["name"])
        preclassified_edges.append(
            _PreclassifiedEdge(
                edge_id=edge_id,
                u=u_id,
                v=v_id,
                name=edge_name,
                length_m=length_m,
                speed_kmh=speed_kmh,
                line=line,
                intersecting_sar=intersecting_sar,
                travel_time_min=travel_time_min,
            )
        )
        if not intersecting_sar:
            base_graph.add_edge(
                u_id,
                v_id,
                edge_id=edge_id,
                name=edge_name,
                length_m=length_m,
                speed_kmh=speed_kmh,
                weight=travel_time_min,
            )

    raw_zones = seed["zones"]
    raw_depots = seed["depots"]
    raw_facilities = seed["facilities"]
    assert isinstance(raw_zones, list) and isinstance(raw_depots, list) and isinstance(raw_facilities, list)

    zones = tuple(z for z in raw_zones if isinstance(z, dict))
    depots = tuple(d for d in raw_depots if isinstance(d, dict))
    baseline_reachable = frozenset(_reachable_zones(base_graph, zones, depots))

    def _boat_count(depot_entry: dict[str, JsonValue]) -> int:
        units = depot_entry.get("units")
        if isinstance(units, dict) and isinstance(units.get("rescue_boats"), (int, float)):
            return int(units["rescue_boats"])
        return 0

    boat_depot = max(depots, key=_boat_count)
    facilities = _build_static_facilities(raw_facilities, depots)

    return _StaticSpatialContext(
        nodes_by_id=nodes_by_id,
        zones=zones,
        depots=depots,
        boat_depot=boat_depot,
        sar_features=tuple(sar_features),
        preclassified_edges=tuple(preclassified_edges),
        base_graph=base_graph,
        baseline_reachable=baseline_reachable,
        facilities=facilities,
        max_speed_kmh=max_speed_kmh,
    )


def _sever_blocked_edges(
    ctx: _StaticSpatialContext,
    detections: list[DetectionRecord],
    graph: nx.Graph,
) -> list[JsonDict]:
    """Sever SAR-inundated and UAV-obstructed road segments while preserving safe bridges.

    Args:
        ctx: Memoized static spatial context.
        detections: Georeferenced UAV detections.
        graph: Mutable road NetworkX graph cloned from ctx.base_graph.

    Returns:
        GeoJSON Feature dictionaries representing severed road corridors.
    """
    nodes_by_id = ctx.nodes_by_id
    road_blocked_geoms: list[tuple[str, Polygon, Point]] = [
        (det.id, Point(det.lon, det.lat).buffer(ROAD_BLOCK_BUFFER_DEG), Point(det.lon, det.lat))
        for det in detections
        if det.object_class == "road_blocked"
    ]

    blocked_features: list[JsonDict] = []
    candidate_det_sever: list[tuple[float, _PreclassifiedEdge, list[str]]] = []

    for item in ctx.preclassified_edges:
        u_node, v_node = nodes_by_id[item.u], nodes_by_id[item.v]
        intersecting_dets = (
            [
                (det_id, item.line.distance(pt))
                for det_id, buf, pt in road_blocked_geoms
                if item.line.intersects(buf)
            ]
            if road_blocked_geoms
            else []
        )

        if item.intersecting_sar:
            blockers: list[JsonValue] = [
                *item.intersecting_sar,
                *(det_id for det_id, _ in intersecting_dets),
            ]
            blocked_features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [u_node["lon"], u_node["lat"]],
                            [v_node["lon"], v_node["lat"]],
                        ],
                    },
                    "properties": {
                        "edge_id": item.edge_id,
                        "name": item.name,
                        "blocked_by": blockers,
                        "block_reason": "sar_inundation",
                        "length_m": item.length_m,
                    },
                }
            )
        elif intersecting_dets:
            min_dist = min(dist for _, dist in intersecting_dets)
            det_ids = [det_id for det_id, _ in intersecting_dets]
            candidate_det_sever.append((min_dist, item, det_ids))

    candidate_det_sever.sort(key=lambda entry: entry[0])
    for _, item, det_ids in candidate_det_sever:
        if not graph.has_edge(item.u, item.v):
            continue
        edge_attrs = dict(graph[item.u][item.v])
        graph.remove_edge(item.u, item.v)
        after_reachable = _reachable_zones(graph, ctx.zones, ctx.depots)

        if ctx.baseline_reachable.issubset(after_reachable):
            u_node, v_node = nodes_by_id[item.u], nodes_by_id[item.v]
            blocked_features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [u_node["lon"], u_node["lat"]],
                            [v_node["lon"], v_node["lat"]],
                        ],
                    },
                    "properties": {
                        "edge_id": item.edge_id,
                        "name": item.name,
                        "blocked_by": list(det_ids),
                        "block_reason": "uav_road_blocked",
                        "length_m": item.length_m,
                    },
                }
            )
        else:
            graph.add_edge(item.u, item.v, **edge_attrs)

    return blocked_features


def _compute_astar_zone_routes(
    ctx: _StaticSpatialContext,
    graph: nx.Graph,
    det_counts_by_zone: dict[str, int],
) -> tuple[list[JsonDict], list[JsonDict]]:
    """Compute optimal A* detour corridors from emergency depots to each crisis zone.

    Uses an admissible geodesic lower-bound heuristic h(n1, n2) = d_km / v_max * 60
    so A* guarantees optimal minimum-ETA paths identical to Dijkstra while pruning search.

    Args:
        ctx: Memoized static spatial context.
        graph: Severed road NetworkX graph.
        det_counts_by_zone: Per-zone active UAV detection counts.

    Returns:
        Tuple of (safe_route_features, affected_zones).
    """
    nodes_by_id = ctx.nodes_by_id
    max_speed = ctx.max_speed_kmh

    def _astar_heuristic(node_a: str, node_b: str) -> float:
        na, nb = nodes_by_id[node_a], nodes_by_id[node_b]
        dist_km = _haversine_km(
            float(na["lat"]),  # type: ignore[arg-type]
            float(na["lon"]),  # type: ignore[arg-type]
            float(nb["lat"]),  # type: ignore[arg-type]
            float(nb["lon"]),  # type: ignore[arg-type]
        )
        return (dist_km / max_speed) * MINUTES_PER_HOUR

    safe_route_features: list[JsonDict] = []
    affected_zones: list[JsonDict] = []

    for zone in ctx.zones:
        zone_id = str(zone["id"])
        zone_name = str(zone["name"])
        target_node = str(zone["node_id"])
        pop_at_risk = int(zone["population_at_risk"])  # type: ignore[arg-type]
        vuln_ratio = float(zone.get("vulnerable_ratio", 0.0))  # type: ignore[arg-type]

        best_depot: dict[str, JsonValue] | None = None
        best_eta: float | None = None
        best_path: list[str] | None = None

        for depot in ctx.depots:
            src_node = str(depot["node_id"])
            if nx.has_path(graph, src_node, target_node):
                path = nx.astar_path(
                    graph, src_node, target_node, heuristic=_astar_heuristic, weight="weight"
                )
                eta = float(
                    nx.astar_path_length(
                        graph, src_node, target_node, heuristic=_astar_heuristic, weight="weight"
                    )
                )
                if best_eta is None or eta < best_eta:
                    best_eta = eta
                    best_depot = depot
                    best_path = path

        if best_path is not None and best_depot is not None and best_eta is not None:
            distance_m = int(
                sum(graph[u][v]["length_m"] for u, v in zip(best_path[:-1], best_path[1:]))
            )
            eta_rounded = round(best_eta, 1)
            coords: list[JsonValue] = [
                [nodes_by_id[nid]["lon"], nodes_by_id[nid]["lat"]] for nid in best_path
            ]
            node_path_json: list[JsonValue] = [str(nid) for nid in best_path]
            safe_route_features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {
                        "zone_id": zone_id,
                        "zone_name": zone_name,
                        "depot_id": best_depot["id"],
                        "depot_name": best_depot["name"],
                        "distance_m": distance_m,
                        "eta_min": eta_rounded,
                        "node_path": node_path_json,
                        "is_critical_evac": pop_at_risk >= CRITICAL_EVAC_POPULATION
                        or det_counts_by_zone.get(zone_id, 0) >= CRITICAL_EVAC_DETECTIONS,
                    },
                }
            )
            affected_zones.append(
                {
                    "zone_id": zone_id,
                    "zone_name": zone_name,
                    "accessible": True,
                    "road_accessible": True,
                    "access_mode": "road_detour",
                    "assigned_depot": best_depot["id"],
                    "assigned_depot_name": best_depot["name"],
                    "route_eta_min": eta_rounded,
                    "route_distance_m": distance_m,
                    "detection_count": det_counts_by_zone.get(zone_id, 0),
                    "population_at_risk": pop_at_risk,
                    "vulnerable_ratio": vuln_ratio,
                }
            )
        else:
            affected_zones.append(
                {
                    "zone_id": zone_id,
                    "zone_name": zone_name,
                    "accessible": False,
                    "road_accessible": False,
                    "access_mode": "boat_or_air_only",
                    "assigned_depot": ctx.boat_depot["id"],
                    "assigned_depot_name": ctx.boat_depot["name"],
                    "route_eta_min": None,
                    "route_distance_m": None,
                    "detection_count": det_counts_by_zone.get(zone_id, 0),
                    "population_at_risk": pop_at_risk,
                    "vulnerable_ratio": vuln_ratio,
                }
            )

    return safe_route_features, affected_zones


def run_spatial_analysis(detections: list[DetectionRecord]) -> SpatialResponse:
    """Execute Sentinel-1 SAR Otsu masking, Shapely road severing, and A* rerouting.

    Args:
        detections: Georeferenced airborne UAV detections from the vision module.

    Returns:
        SpatialResponse containing SAR flood polygons, severed roads, and safe A* routes.
    """
    ctx = _get_static_spatial_context()
    graph = ctx.base_graph.copy()

    blocked_features = _sever_blocked_edges(ctx, detections, graph)

    det_counts_by_zone: dict[str, int] = {}
    for det in detections:
        det_counts_by_zone[det.zone_id] = det_counts_by_zone.get(det.zone_id, 0) + 1

    safe_route_features, affected_zones = _compute_astar_zone_routes(
        ctx, graph, det_counts_by_zone
    )

    total_edges = max(len(ctx.preclassified_edges), 1)
    blocked_pct = round(100.0 * len(blocked_features) / total_edges, 1)

    return SpatialResponse(
        sar_flood_geojson={"type": "FeatureCollection", "features": list(ctx.sar_features)},
        blocked_roads_geojson={"type": "FeatureCollection", "features": blocked_features},
        safe_routes_geojson={"type": "FeatureCollection", "features": safe_route_features},
        facilities=[dict(fac) for fac in ctx.facilities],
        blocked_road_pct=blocked_pct,
        affected_zones=affected_zones,
    )
