"""Sentinel-1 SAR Otsu inundation masking, Shapely road severing, and NetworkX Dijkstra routing."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from schemas import DetectionRecord, SpatialResponse

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_mission.json"
SAR_GRID_SIZE = 256
ROAD_BLOCK_BUFFER_DEG = 0.00035


@dataclass(frozen=True)
class _PreclassifiedEdge:
    edge: dict[str, Any]
    line: LineString
    intersecting_sar: tuple[str, ...]
    travel_time_min: float


@dataclass(frozen=True)
class _StaticSpatialContext:
    nodes_by_id: dict[str, dict[str, Any]]
    zones: tuple[dict[str, Any], ...]
    depots: tuple[dict[str, Any], ...]
    boat_depot: dict[str, Any]
    sar_features: tuple[dict[str, Any], ...]
    preclassified_edges: tuple[_PreclassifiedEdge, ...]
    base_graph: nx.Graph
    baseline_reachable: frozenset[str]
    facilities: tuple[dict[str, Any], ...]


@lru_cache(maxsize=1)
def _load_seed() -> dict[str, Any]:
    """Load and memoize the static crisis seed mission JSON."""
    with SEED_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _lonlat_to_pixel(
    lon: float,
    lat: float,
    bbox: dict[str, float],
    width: int,
    height: int,
) -> tuple[int, int]:
    """Map WGS-84 (lon, lat) onto 2D SAR raster pixel coordinates."""
    x_norm = (lon - bbox["min_lon"]) / max(bbox["max_lon"] - bbox["min_lon"], 1e-9)
    y_norm = (bbox["max_lat"] - lat) / max(bbox["max_lat"] - bbox["min_lat"], 1e-9)
    px = int(np.clip(round(x_norm * (width - 1)), 0, width - 1))
    py = int(np.clip(round(y_norm * (height - 1)), 0, height - 1))
    return px, py


def _polygon_area_km2(poly: Polygon, mean_lat: float) -> float:
    """Approximate planar area in km^2 from degree-space polygon at given latitude."""
    km_per_deg_lat = 111.132
    km_per_deg_lon = 111.320 * math.cos(math.radians(mean_lat))
    return float(poly.area) * km_per_deg_lat * km_per_deg_lon


def _run_sar_change_detection(
    seed: dict[str, Any],
) -> tuple[list[tuple[str, Polygon]], list[dict[str, Any]]]:
    """Synthesize pre/post Sentinel-1 SAR grids, apply log-ratio differencing and Otsu thresholding."""
    bbox = seed["mission"]["bbox"]
    h = SAR_GRID_SIZE
    w = SAR_GRID_SIZE
    rng = np.random.default_rng(42)

    pre_db = rng.normal(loc=-9.5, scale=0.75, size=(h, w)).astype(np.float32)
    post_db = pre_db + rng.normal(loc=0.0, scale=0.35, size=(h, w)).astype(np.float32)

    poly_masks: list[tuple[dict[str, Any], Polygon, np.ndarray]] = []
    for poly_data in seed["sar_flood_polygons"]:
        ring = poly_data["coordinates"][0]
        geom = Polygon(ring)
        pts = np.array(
            [_lonlat_to_pixel(lon, lat, bbox, w, h) for lon, lat in ring],
            dtype=np.int32,
        )
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)

        drop_db = float(poly_data["log_ratio_db"])
        water_speckle = rng.normal(loc=drop_db, scale=0.45, size=(h, w)).astype(np.float32)
        post_db = np.where(mask > 0, pre_db + water_speckle, post_db)
        poly_masks.append((poly_data, geom, mask))

    pre_linear = np.power(10.0, pre_db / 10.0, dtype=np.float32)
    post_linear = np.power(10.0, post_db / 10.0, dtype=np.float32)
    log_ratio_db = 10.0 * np.log10(
        np.clip(post_linear, 1e-6, None) / np.clip(pre_linear, 1e-6, None)
    )

    max_drop_scale = 15.0
    drop_mag = np.clip(-log_ratio_db, 0.0, max_drop_scale)
    drop_u8 = np.clip((drop_mag / max_drop_scale) * 255.0, 0, 255).astype(np.uint8)
    otsu_u8, raw_mask = cv2.threshold(
        drop_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    otsu_threshold_db = round(-(float(otsu_u8) / 255.0) * max_drop_scale, 2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inundation_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    inundation_mask = cv2.morphologyEx(inundation_mask, cv2.MORPH_CLOSE, kernel)

    mean_lat = 0.5 * (bbox["min_lat"] + bbox["max_lat"])
    km_per_deg_lat = 111.132
    km_per_deg_lon = 111.320 * math.cos(math.radians(mean_lat))
    grid_area_km2 = (
        (bbox["max_lat"] - bbox["min_lat"])
        * km_per_deg_lat
        * (bbox["max_lon"] - bbox["min_lon"])
        * km_per_deg_lon
    )
    px_area_km2 = grid_area_km2 / float(h * w)

    sar_polygons: list[tuple[str, Polygon]] = []
    sar_features: list[dict[str, Any]] = []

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
            mean_drop = float(poly_data["log_ratio_db"])
            inundation_pct = 100.0
            area_km2 = round(_polygon_area_km2(geom, mean_lat), 3)

        centroid = geom.centroid
        sar_polygons.append((poly_data["id"], geom))
        sar_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": poly_data["coordinates"],
                },
                "properties": {
                    "id": poly_data["id"],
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
    zones: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    depots: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> set[str]:
    """Return zone IDs reachable by road from at least one emergency depot."""
    reachable: set[str] = set()
    for zone in zones:
        target = zone["node_id"]
        if any(nx.has_path(graph, d["node_id"], target) for d in depots):
            reachable.add(zone["id"])
    return reachable


@lru_cache(maxsize=1)
def _get_static_spatial_context() -> _StaticSpatialContext:
    """Memoize Sentinel-1 SAR Otsu masks, road geometries, base graph, and static facilities."""
    seed = _load_seed()
    sar_polygons, sar_features = _run_sar_change_detection(seed)

    nodes_by_id: dict[str, dict[str, Any]] = {
        n["id"]: n for n in seed["road_network"]["nodes"]
    }
    base_graph = nx.Graph()
    for nid, ndata in nodes_by_id.items():
        base_graph.add_node(nid, **ndata)

    preclassified_edges: list[_PreclassifiedEdge] = []
    for edge in seed["road_network"]["edges"]:
        u_node = nodes_by_id[edge["u"]]
        v_node = nodes_by_id[edge["v"]]
        line = LineString(
            [(u_node["lon"], u_node["lat"]), (v_node["lon"], v_node["lat"])]
        )
        intersecting_sar = tuple(
            sar_id for sar_id, poly in sar_polygons if line.intersects(poly)
        )
        travel_time_min = (edge["length_m"] / 1000.0) / edge["speed_kmh"] * 60.0
        preclassified_edges.append(
            _PreclassifiedEdge(
                edge=edge,
                line=line,
                intersecting_sar=intersecting_sar,
                travel_time_min=travel_time_min,
            )
        )
        if not intersecting_sar:
            base_graph.add_edge(
                edge["u"],
                edge["v"],
                edge_id=edge["id"],
                name=edge["name"],
                length_m=edge["length_m"],
                speed_kmh=edge["speed_kmh"],
                weight=travel_time_min,
            )

    zones = tuple(seed["zones"])
    depots = tuple(seed["depots"])
    baseline_reachable = frozenset(_reachable_zones(base_graph, zones, depots))
    boat_depot = max(
        depots,
        key=lambda d: int(d.get("units", {}).get("rescue_boats", 0)),
    )

    facilities: list[dict[str, Any]] = []
    for fac in seed["facilities"]:
        facilities.append(
            {
                "id": fac["id"],
                "name": fac["name"],
                "type": fac["type"],
                "category": fac["type"],
                "lat": fac["lat"],
                "lon": fac["lon"],
                "capacity": fac.get("capacity"),
                "node_id": fac.get("node_id"),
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

    return _StaticSpatialContext(
        nodes_by_id=nodes_by_id,
        zones=zones,
        depots=depots,
        boat_depot=boat_depot,
        sar_features=tuple(sar_features),
        preclassified_edges=tuple(preclassified_edges),
        base_graph=base_graph,
        baseline_reachable=baseline_reachable,
        facilities=tuple(facilities),
    )


def run_spatial_analysis(detections: list[DetectionRecord]) -> SpatialResponse:
    """Multi-temporal SAR flood mask, Shapely road severing, and NetworkX Dijkstra safe routing."""
    ctx = _get_static_spatial_context()
    nodes_by_id = ctx.nodes_by_id
    graph = ctx.base_graph.copy()

    road_blocked_geoms: list[tuple[str, Polygon, Point]] = [
        (det.id, Point(det.lon, det.lat).buffer(ROAD_BLOCK_BUFFER_DEG), Point(det.lon, det.lat))
        for det in detections
        if det.object_class == "road_blocked"
    ]

    blocked_features: list[dict[str, Any]] = []
    candidate_det_sever: list[tuple[float, dict[str, Any], list[str]]] = []
    total_edges = len(ctx.preclassified_edges)

    for item in ctx.preclassified_edges:
        edge = item.edge
        u_node = nodes_by_id[edge["u"]]
        v_node = nodes_by_id[edge["v"]]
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
            blockers = list(item.intersecting_sar) + [det_id for det_id, _ in intersecting_dets]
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
                        "edge_id": edge["id"],
                        "name": edge["name"],
                        "blocked_by": blockers,
                        "block_reason": "sar_inundation",
                        "length_m": edge["length_m"],
                    },
                }
            )
        elif intersecting_dets:
            min_dist = min(dist for _, dist in intersecting_dets)
            det_ids = [det_id for det_id, _ in intersecting_dets]
            candidate_det_sever.append((min_dist, edge, det_ids))

    zones = ctx.zones
    depots = ctx.depots
    baseline_reachable = ctx.baseline_reachable

    candidate_det_sever.sort(key=lambda entry: entry[0])
    for _, edge, det_ids in candidate_det_sever:
        u, v = edge["u"], edge["v"]
        if not graph.has_edge(u, v):
            continue
        edge_attrs = dict(graph[u][v])
        graph.remove_edge(u, v)
        after_reachable = _reachable_zones(graph, zones, depots)

        if baseline_reachable.issubset(after_reachable):
            u_node = nodes_by_id[u]
            v_node = nodes_by_id[v]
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
                        "edge_id": edge["id"],
                        "name": edge["name"],
                        "blocked_by": det_ids,
                        "block_reason": "uav_road_blocked",
                        "length_m": edge["length_m"],
                    },
                }
            )
        else:
            graph.add_edge(u, v, **edge_attrs)

    safe_route_features: list[dict[str, Any]] = []
    affected_zones: list[dict[str, Any]] = []

    det_counts_by_zone: dict[str, int] = {}
    for det in detections:
        det_counts_by_zone[det.zone_id] = det_counts_by_zone.get(det.zone_id, 0) + 1

    boat_depot = ctx.boat_depot

    for zone in zones:
        target_node = zone["node_id"]
        best_depot: dict[str, Any] | None = None
        best_eta: float | None = None
        best_path: list[str] | None = None

        for depot in depots:
            src_node = depot["node_id"]
            if nx.has_path(graph, src_node, target_node):
                path = nx.dijkstra_path(graph, src_node, target_node, weight="weight")
                eta = float(
                    nx.dijkstra_path_length(graph, src_node, target_node, weight="weight")
                )
                if best_eta is None or eta < best_eta:
                    best_eta = eta
                    best_depot = depot
                    best_path = path

        if best_path is not None and best_depot is not None and best_eta is not None:
            distance_m = int(
                sum(
                    graph[u][v]["length_m"]
                    for u, v in zip(best_path[:-1], best_path[1:])
                )
            )
            eta_rounded = round(best_eta, 1)
            coords = [
                [nodes_by_id[nid]["lon"], nodes_by_id[nid]["lat"]]
                for nid in best_path
            ]
            safe_route_features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {
                        "zone_id": zone["id"],
                        "zone_name": zone["name"],
                        "depot_id": best_depot["id"],
                        "depot_name": best_depot["name"],
                        "distance_m": distance_m,
                        "eta_min": eta_rounded,
                        "node_path": best_path,
                        "is_critical_evac": zone["population_at_risk"] >= 2000
                        or det_counts_by_zone.get(zone["id"], 0) >= 2,
                    },
                }
            )
            affected_zones.append(
                {
                    "zone_id": zone["id"],
                    "zone_name": zone["name"],
                    "accessible": True,
                    "road_accessible": True,
                    "access_mode": "road_detour",
                    "assigned_depot": best_depot["id"],
                    "assigned_depot_name": best_depot["name"],
                    "route_eta_min": eta_rounded,
                    "route_distance_m": distance_m,
                    "detection_count": det_counts_by_zone.get(zone["id"], 0),
                    "population_at_risk": zone["population_at_risk"],
                    "vulnerable_ratio": zone.get("vulnerable_ratio", 0.0),
                }
            )
        else:
            affected_zones.append(
                {
                    "zone_id": zone["id"],
                    "zone_name": zone["name"],
                    "accessible": False,
                    "road_accessible": False,
                    "access_mode": "boat_or_air_only",
                    "assigned_depot": boat_depot["id"],
                    "assigned_depot_name": boat_depot["name"],
                    "route_eta_min": None,
                    "route_distance_m": None,
                    "detection_count": det_counts_by_zone.get(zone["id"], 0),
                    "population_at_risk": zone["population_at_risk"],
                    "vulnerable_ratio": zone.get("vulnerable_ratio", 0.0),
                }
            )

    blocked_pct = round(100.0 * len(blocked_features) / max(total_edges, 1), 1)

    return SpatialResponse(
        sar_flood_geojson={"type": "FeatureCollection", "features": list(ctx.sar_features)},
        blocked_roads_geojson={"type": "FeatureCollection", "features": blocked_features},
        safe_routes_geojson={"type": "FeatureCollection", "features": safe_route_features},
        facilities=[dict(fac) for fac in ctx.facilities],
        blocked_road_pct=blocked_pct,
        affected_zones=affected_zones,
    )
