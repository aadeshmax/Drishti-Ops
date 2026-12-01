"""UAV EO/IR computer vision simulation, NavIC L5/S pinhole georeferencing, and Gemini damage verification."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from schemas import (
    DetectionRecord,
    GeorefMetrics,
    VisionResponse,
    VisualDamageReport,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED_PATH = DATA_DIR / "seed_mission.json"
DEFAULT_VIDEO_PATH = DATA_DIR / "sample_uav.mp4"
ANNOTATED_VIDEO_PATH = DATA_DIR / "annotated_uav.webm"
ANNOTATED_MP4_FALLBACK_PATH = DATA_DIR / "annotated_uav.mp4"
KEYFRAME_PATH = DATA_DIR / "keyframe.jpg"
ANNOTATED_KEYFRAME_PATH = DATA_DIR / "annotated_keyframe.jpg"

WGS84_RADIUS_M = 6378137.0

# Camera-to-Body (NED) fixed mount rotation for a nadir-pointing UAV gimbal:
# Image +u (right) -> Body +East (y_b)
# Image +v (down)  -> Body -North (-x_b)
# Image +z (optic) -> Body +Down (z_b)
_R_CAM_TO_BODY = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# BGR colors for OpenCV annotations
_CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (68, 68, 239),             # Red (critical)
    "building_destroyed": (60, 76, 231), # Deep red
    "road_blocked": (0, 165, 255),       # Amber/Orange
    "building_damaged": (30, 144, 255),  # Orange
    "vehicle": (212, 182, 6),            # Cyan
    "building_intact": (129, 185, 16),   # Emerald
}

_LAST_VISION_RESULT: VisionResponse | None = None
_CACHED_VIDEO_RENDER: tuple[int, int, float, Path] | None = None


@lru_cache(maxsize=1)
def _load_seed() -> dict[str, Any]:
    """Load and memoize the static Velachery/Adyar crisis seed configuration."""
    with SEED_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _get_cached_k_inv() -> np.ndarray:
    """Memoize the inverse 3x3 pinhole camera intrinsic matrix K^-1."""
    seed = _load_seed()
    k_mat = _build_intrinsic_matrix(seed["camera_intrinsics"])
    return np.linalg.inv(k_mat)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS-84 coordinates."""
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _build_intrinsic_matrix(intrinsics: dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            [float(intrinsics["fx"]), 0.0, float(intrinsics["cx"])],
            [0.0, float(intrinsics["fy"]), float(intrinsics["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _build_rotation_body_to_ned(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Build 3D ZYX (yaw-pitch-roll) body-to-NED rotation matrix."""
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)

    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cr, -sr],
            [0.0, sr, cr],
        ],
        dtype=np.float64,
    )
    ry = np.array(
        [
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ],
        dtype=np.float64,
    )
    rz = np.array(
        [
            [cy, -sy, 0.0],
            [sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return rz @ ry @ rx


def _project_pixel_to_wgs84(
    u: float,
    v: float,
    k_inv: np.ndarray,
    uav_lat: float,
    uav_lon: float,
    alt_agl: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
) -> tuple[float, float]:
    """Project image pixel (u, v) through pinhole camera onto ground plane at z = -alt_agl (NED)."""
    r_body_to_ned = _build_rotation_body_to_ned(roll_deg, pitch_deg, yaw_deg)
    r_cam_to_ned = r_body_to_ned @ _R_CAM_TO_BODY

    ray_cam = k_inv @ np.array([u, v, 1.0], dtype=np.float64)
    ray_ned = r_cam_to_ned @ ray_cam

    # In NED frame, UAV sits at z = -alt_agl and ground plane is z = 0.
    # Downward ray has positive ray_ned[2]; intersect -alt_agl + t * ray_ned[2] = 0.
    dz = float(ray_ned[2])
    if dz <= 1e-6:
        dz = 1e-6
    t = float(alt_agl) / dz

    dn_m = t * float(ray_ned[0])
    de_m = t * float(ray_ned[1])

    d_lat = math.degrees(dn_m / WGS84_RADIUS_M)
    cos_lat = max(1e-6, math.cos(math.radians(uav_lat)))
    d_lon = math.degrees(de_m / (WGS84_RADIUS_M * cos_lat))

    return round(uav_lat + d_lat, 6), round(uav_lon + d_lon, 6)


def _evaluate_monte_carlo_georef(
    raw_detections: list[dict[str, Any]],
    telemetry_by_frame: dict[int, dict[str, Any]],
    k_inv: np.ndarray,
    sample_count: int = 50,
    target_m: float = 10.0,
) -> GeorefMetrics:
    """50-sample Monte Carlo accuracy evaluator injecting +/-1.5m GNSS & +/-0.5 deg gimbal noise."""
    rng = np.random.default_rng(42)
    errors_m: list[float] = []

    for i in range(sample_count):
        item = raw_detections[i % len(raw_detections)]
        telem = telemetry_by_frame[int(item["frame_id"])]
        x1, y1, x2, y2 = item["bbox"]
        u = 0.5 * (float(x1) + float(x2))
        v = 0.5 * (float(y1) + float(y2))

        true_lat, true_lon = _project_pixel_to_wgs84(
            u=u,
            v=v,
            k_inv=k_inv,
            uav_lat=float(telem["lat"]),
            uav_lon=float(telem["lon"]),
            alt_agl=float(telem["alt_agl"]),
            roll_deg=float(telem["roll"]),
            pitch_deg=float(telem["pitch"]),
            yaw_deg=float(telem["yaw"]),
        )

        # Inject realistic UAV GNSS error (+/- 1.5m) and gimbal attitude jitter (+/- 0.5 deg)
        gnss_dn = float(rng.normal(0.0, 1.5))
        gnss_de = float(rng.normal(0.0, 1.5))
        d_roll = float(rng.normal(0.0, 0.5))
        d_pitch = float(rng.normal(0.0, 0.5))
        d_yaw = float(rng.normal(0.0, 0.5))

        cos_lat = max(1e-6, math.cos(math.radians(float(telem["lat"]))))
        noisy_uav_lat = float(telem["lat"]) + math.degrees(gnss_dn / WGS84_RADIUS_M)
        noisy_uav_lon = float(telem["lon"]) + math.degrees(gnss_de / (WGS84_RADIUS_M * cos_lat))

        est_lat, est_lon = _project_pixel_to_wgs84(
            u=u,
            v=v,
            k_inv=k_inv,
            uav_lat=noisy_uav_lat,
            uav_lon=noisy_uav_lon,
            alt_agl=float(telem["alt_agl"]),
            roll_deg=float(telem["roll"]) + d_roll,
            pitch_deg=float(telem["pitch"]) + d_pitch,
            yaw_deg=float(telem["yaw"]) + d_yaw,
        )

        errors_m.append(_haversine_m(true_lat, true_lon, est_lat, est_lon))

    arr = np.array(errors_m, dtype=np.float64)
    mean_err = float(np.mean(arr))
    rmse = float(np.sqrt(np.mean(arr ** 2)))
    max_err = float(np.max(arr))
    within_pct = float(100.0 * np.sum(arr <= target_m) / len(arr))

    return GeorefMetrics(
        mean_error_m=round(mean_err, 2),
        rmse_m=round(rmse, 2),
        max_error_m=round(max_err, 2),
        within_10m_pct=round(within_pct, 1),
        target_m=target_m,
        sample_count=sample_count,
    )


@lru_cache(maxsize=2)
def _build_chennai_aerial_canvas(
    canvas_w: int = 800,
    canvas_h: int = 620,
) -> tuple[np.ndarray, np.ndarray]:
    """Build and memoize a photorealistic aerial EO/IR Chennai flood scene and water mask."""
    rng = np.random.default_rng(1337)

    # 1. Base urban ground (damp soil, concrete aprons, wet Chennai marsh banks)
    base = np.full((canvas_h, canvas_w, 3), (58, 66, 70), dtype=np.float32)
    coarse_noise = cv2.GaussianBlur(
        rng.normal(0.0, 14.0, (canvas_h // 4, canvas_w // 4)).astype(np.float32),
        (0, 0),
        3.0,
    )
    coarse_noise = cv2.resize(coarse_noise, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
    fine_noise = rng.normal(0.0, 4.0, (canvas_h, canvas_w)).astype(np.float32)
    for c in range(3):
        base[:, :, c] += coarse_noise * (0.85 + 0.1 * c) + fine_noise

    canvas = np.clip(base, 18, 235).astype(np.uint8)

    # 2. Muddy floodwater polygons (Velachery Tank overflow + Pallikaranai marsh basin + canal)
    water_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    flood_polys = [
        np.array(
            [
                [0, 310], [115, 290], [230, 320], [340, 295], [460, 340],
                [610, 305], [720, 260], [800, 285], [800, 620], [0, 620],
            ],
            dtype=np.int32,
        ),
        np.array(
            [
                [0, 0], [210, 0], [260, 75], [220, 155], [135, 190], [45, 165], [0, 130],
            ],
            dtype=np.int32,
        ),
        np.array(
            [
                [515, 135], [645, 115], [760, 155], [785, 225], [670, 255], [535, 220],
            ],
            dtype=np.int32,
        ),
    ]
    for poly in flood_polys:
        cv2.fillPoly(water_mask, [poly], 255)
    # Soft organic shoreline feather
    water_mask_blur = cv2.GaussianBlur(water_mask, (17, 17), 5.0)
    water_alpha = (water_mask_blur.astype(np.float32) / 255.0)[:, :, None]

    # Textured muddy floodwater (earthy olive-ochre-brown silt plumes)
    silt_a = cv2.GaussianBlur(
        rng.normal(0.0, 18.0, (canvas_h // 6, canvas_w // 6)).astype(np.float32),
        (0, 0),
        4.0,
    )
    silt_a = cv2.resize(silt_a, (canvas_w, canvas_h), interpolation=cv2.INTER_CUBIC)
    silt_b = cv2.GaussianBlur(
        rng.normal(0.0, 9.0, (canvas_h // 2, canvas_w // 2)).astype(np.float32),
        (0, 0),
        2.0,
    )
    silt_b = cv2.resize(silt_b, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)

    muddy_water = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    muddy_water[:, :, 0] = 46.0 + silt_a * 0.45 + silt_b * 0.35   # B
    muddy_water[:, :, 1] = 66.0 + silt_a * 0.65 + silt_b * 0.45   # G
    muddy_water[:, :, 2] = 74.0 + silt_a * 0.72 + silt_b * 0.50   # R
    muddy_water = np.clip(muddy_water, 22, 138)

    canvas = np.clip(
        canvas.astype(np.float32) * (1.0 - water_alpha) + muddy_water * water_alpha,
        0,
        255,
    ).astype(np.uint8)

    # 3. Multi-lane asphalt roads (Velachery Main Rd E-W + 100ft Bypass N-S)
    asphalt_layer = canvas.copy()
    # Horizontal 4-lane arterial
    cv2.line(asphalt_layer, (0, 215), (canvas_w, 228), (52, 54, 58), 46, cv2.LINE_AA)
    # Vertical 4-lane bypass
    cv2.line(asphalt_layer, (392, 0), (414, canvas_h), (50, 52, 56), 44, cv2.LINE_AA)
    # Secondary feeder road
    cv2.line(asphalt_layer, (140, 220), (165, 580), (55, 57, 61), 22, cv2.LINE_AA)

    # Aggregate grain on asphalt
    road_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.line(road_mask, (0, 215), (canvas_w, 228), 255, 46)
    cv2.line(road_mask, (392, 0), (414, canvas_h), 255, 44)
    cv2.line(road_mask, (140, 220), (165, 580), 255, 22)
    asphalt_grain = rng.normal(0.0, 5.5, (canvas_h, canvas_w, 1)).astype(np.float32)
    asphalt_textured = np.clip(asphalt_layer.astype(np.float32) + asphalt_grain, 28, 120).astype(np.uint8)
    canvas = np.where(road_mask[:, :, None] > 0, asphalt_textured, canvas)

    # Curbs & double yellow median + dashed white lane markings
    cv2.line(canvas, (0, 193), (canvas_w, 206), (112, 116, 120), 2, cv2.LINE_AA)
    cv2.line(canvas, (0, 237), (canvas_w, 250), (112, 116, 120), 2, cv2.LINE_AA)
    cv2.line(canvas, (0, 215), (canvas_w, 228), (76, 126, 148), 2, cv2.LINE_AA)

    cv2.line(canvas, (371, 0), (393, canvas_h), (110, 114, 118), 2, cv2.LINE_AA)
    cv2.line(canvas, (413, 0), (435, canvas_h), (110, 114, 118), 2, cv2.LINE_AA)
    cv2.line(canvas, (392, 0), (414, canvas_h), (76, 126, 148), 2, cv2.LINE_AA)

    for x in range(16, canvas_w, 34):
        if 368 <= x <= 436:
            continue
        y_mid = int(215 + (x / canvas_w) * 13)
        cv2.line(canvas, (x, y_mid - 11), (x + 16, y_mid - 11), (172, 176, 180), 1, cv2.LINE_AA)
        cv2.line(canvas, (x, y_mid + 11), (x + 16, y_mid + 11), (172, 176, 180), 1, cv2.LINE_AA)

    for y in range(16, canvas_h, 34):
        if 190 <= y <= 254:
            continue
        x_mid = int(392 + (y / canvas_h) * 22)
        cv2.line(canvas, (x_mid - 11, y), (x_mid - 11, y + 16), (172, 176, 180), 1, cv2.LINE_AA)
        cv2.line(canvas, (x_mid + 11, y), (x_mid + 11, y + 16), (172, 176, 180), 1, cv2.LINE_AA)

    # Floodwater encroachment over lower road segments (submerged causeway)
    submerge_mask = (water_mask_blur > 120) & (road_mask > 0)
    submerge_alpha = np.where(submerge_mask, 0.72, 0.0).astype(np.float32)[:, :, None]
    canvas = np.clip(
        canvas.astype(np.float32) * (1.0 - submerge_alpha) + muddy_water * submerge_alpha,
        0,
        255,
    ).astype(np.uint8)

    # 4. Concrete building rooftops with shadows, parapets, water tanks & AC units
    buildings = [
        # (x1, y1, x2, y2, base_bgr, damaged)
        (165, 92, 275, 172, (118, 122, 126), False),
        (292, 74, 358, 165, (108, 113, 120), False),
        (454, 62, 578, 146, (124, 126, 130), True),
        (595, 48, 695, 118, (112, 118, 124), False),
        (465, 258, 565, 332, (104, 108, 116), True),
        (215, 268, 338, 352, (114, 118, 122), False),
        (58, 252, 128, 318, (106, 112, 118), False),
        (595, 272, 692, 344, (98, 104, 110), True),
        (240, 392, 332, 468, (102, 106, 114), False),
        (468, 385, 572, 464, (110, 114, 120), False),
    ]
    for x1, y1, x2, y2, color, damaged in buildings:
        # Directional cast shadow (SE)
        shadow_roi = canvas[y1 + 7 : min(canvas_h, y2 + 9), x1 + 7 : min(canvas_w, x2 + 9)]
        if shadow_roi.size > 0:
            canvas[y1 + 7 : min(canvas_h, y2 + 9), x1 + 7 : min(canvas_w, x2 + 9)] = (
                shadow_roi.astype(np.float32) * 0.56
            ).astype(np.uint8)

        # Weathered concrete roof slab
        roof_h, roof_w = y2 - y1, x2 - x1
        roof = np.full((roof_h, roof_w, 3), color, dtype=np.float32)
        roof += rng.normal(0.0, 6.0, (roof_h, roof_w, 1)).astype(np.float32)
        canvas[y1:y2, x1:x2] = np.clip(roof, 35, 185).astype(np.uint8)

        # Parapet border
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (146, 150, 154), 2)
        cv2.rectangle(canvas, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (78, 82, 86), 1)

        # Rooftop stair-headroom & water tanks (Chennai Sintex tanks + HVAC)
        cv2.rectangle(canvas, (x1 + 10, y1 + 10), (x1 + 30, y1 + 26), (92, 96, 102), -1)
        cv2.circle(canvas, (x2 - 16, y1 + 16), 5, (140, 116, 86), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x2 - 28, y1 + 16), 4, (165, 168, 170), -1, cv2.LINE_AA)

        if damaged:
            # Structural rubble / collapsed corner
            rubble_pts = np.array(
                [
                    [x1 + roof_w // 2, y1 + 8],
                    [x2 - 6, y1 + roof_h // 2],
                    [x2 - 18, y2 - 8],
                    [x1 + roof_w // 3, y2 - 12],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [rubble_pts], (64, 68, 76))
            for _ in range(14):
                rx = int(rng.integers(x1 + roof_w // 3, max(x1 + roof_w // 3 + 1, x2 - 8)))
                ry = int(rng.integers(y1 + 10, max(y1 + 11, y2 - 10)))
                cv2.rectangle(canvas, (rx, ry), (rx + 4, ry + 3), (128, 126, 124), -1)

    # 5. Wet urban tree/palm canopy clusters along marsh banks
    canopy_centers = [
        (85, 185), (112, 198), (345, 265), (448, 172),
        (522, 168), (620, 245), (710, 355), (185, 378),
    ]
    for cx, cy in canopy_centers:
        for _ in range(6):
            ox = int(rng.integers(-14, 15))
            oy = int(rng.integers(-12, 13))
            rad = int(rng.integers(7, 13))
            cv2.circle(canvas, (cx + ox, cy + oy), rad, (42, 62, 46), -1, cv2.LINE_AA)

    return canvas, water_mask


def ensure_sample_video(video_path: Path | None = None, force: bool = False) -> Path:
    """Generate a 6-second 640x480 photorealistic EO/IR Chennai flood UAV simulation clip."""
    target = video_path or DEFAULT_VIDEO_PATH
    marker_path = target.with_suffix(".eoir_v2")
    if not force and target.exists() and target.stat().st_size > 1024 and marker_path.exists():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640, 480
    fps = 24
    total_frames = 6 * fps  # 144 frames

    canvas, water_mask = _build_chennai_aerial_canvas(800, 620)
    canvas_h, canvas_w = canvas.shape[:2]

    # Precompute radial optical vignette mask (1.0 center -> 0.68 corners)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)
    vignette = np.clip(1.0 - 0.30 * (nx * nx + ny * ny), 0.66, 1.0)[:, :, None]

    # Precompute coordinate grids for animated muddy floodwater wave shimmer
    wx_grid = xx * 0.085
    wy_grid = yy * 0.14
    rng = np.random.default_rng(2026)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, float(fps), (width, height))

    try:
        for i in range(total_frames):
            t = i / max(1, total_frames - 1)
            # Smooth gimbal-stabilized airborne flight drift across flooded Chennai
            x0 = int(round(40 + t * (canvas_w - width - 80) + 4.0 * math.sin(i * 0.09)))
            y0 = int(round(35 + t * (canvas_h - height - 70) + 3.0 * math.cos(i * 0.07)))
            x0 = max(0, min(canvas_w - width, x0))
            y0 = max(0, min(canvas_h - height, y0))

            crop = canvas[y0 : y0 + height, x0 : x0 + width].astype(np.float32)
            wmask = (water_mask[y0 : y0 + height, x0 : x0 + width] > 0)

            # Animated muddy floodwater wave ripples + subtle specular glint
            phase = i * 0.22
            wave = (
                np.sin(wx_grid + wy_grid * 0.6 + phase)
                + 0.55 * np.sin(wx_grid * 1.7 - wy_grid * 0.9 + phase * 1.35)
            )
            ripple_delta = (wave * 5.2).astype(np.float32)
            crop[:, :, 0] += np.where(wmask, ripple_delta * 0.75, 0.0)
            crop[:, :, 1] += np.where(wmask, ripple_delta * 0.95, 0.0)
            crop[:, :, 2] += np.where(wmask, ripple_delta * 1.05, 0.0)

            # Subtle EO/IR optical vignette + sensor grain
            grain = rng.normal(0.0, 2.8, (height, width, 1)).astype(np.float32)
            frame = np.clip(crop * vignette + grain, 0, 255).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    marker_path.write_text("eoir-v2", encoding="utf-8")
    return target


def _format_nmea_latlon(lat: float, lon: float) -> tuple[str, str]:
    lat_deg = int(abs(lat))
    lat_min = (abs(lat) - lat_deg) * 60.0
    lon_deg = int(abs(lon))
    lon_min = (abs(lon) - lon_deg) * 60.0
    return f"{lat_deg:02d}{lat_min:07.4f}", f"{lon_deg:03d}{lon_min:07.4f}"


def _draw_tactical_bbox(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    label: str,
) -> None:
    """Draw a crisp EO/IR bounding box with corner brackets and translucent confidence tag."""
    h, w = frame.shape[:2]
    x1, y1 = max(2, min(w - 3, x1)), max(32, min(h - 32, y1))
    x2, y2 = max(x1 + 6, min(w - 2, x2)), max(y1 + 6, min(h - 30, y2))

    # Crisp outer frame
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    # Reinforced L-shaped corner brackets
    corner = max(6, min(14, (x2 - x1) // 4, (y2 - y1) // 4))
    cv2.line(frame, (x1, y1), (x1 + corner, y1), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - corner, y1), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + corner, y2), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - corner, y2), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), color, 2, cv2.LINE_AA)

    # Translucent dark tag pill
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
    tag_x1 = x1
    tag_y2 = max(34 + th + 6, y1 - 3)
    tag_y1 = max(32, tag_y2 - th - 6)
    tag_x2 = min(w - 2, tag_x1 + tw + 10)

    roi = frame[tag_y1:tag_y2, tag_x1:tag_x2]
    if roi.size > 0:
        overlay = np.full_like(roi, (14, 16, 20))
        cv2.addWeighted(overlay, 0.78, roi, 0.22, 0.0, roi)
    cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x2, tag_y2), color, 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        label,
        (tag_x1 + 5, tag_y2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )


def _annotate_uav_video(
    source_path: Path,
    output_path: Path,
    keyframe_path: Path,
    annotated_keyframe_path: Path,
    telemetry_list: list[dict[str, Any]],
    detections_by_frame: dict[int, list[DetectionRecord]],
) -> tuple[float, Path]:
    """Annotate UAV video with EO/IR reticle, crisp bboxes, and scrolling NavIC $GNRMC HUD; encode VP80 WebM."""
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source UAV video: {source_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Source UAV video has no readable frames: {source_path}")

    total_frames = len(frames)
    num_telem = max(1, len(telemetry_list))

    # Pick the peak-detection telemetry slice for the poster / Gemini keyframe
    best_telem_idx = 0
    best_score = (-1, -1)
    for t_idx, telem in enumerate(telemetry_list):
        f_dets = detections_by_frame.get(int(telem["frame_id"]), [])
        crit_count = sum(1 for d in f_dets if d.severity == "critical")
        score = (len(f_dets), crit_count)
        if score > best_score:
            best_score = score
            best_telem_idx = t_idx

    slice_start = (best_telem_idx * total_frames) // num_telem
    slice_end = ((best_telem_idx + 1) * total_frames) // num_telem
    keyframe_idx = min(total_frames - 1, max(0, (slice_start + slice_end) // 2))

    def _render_with_codec(target_file: Path, codec_name: str) -> tuple[bool, float]:
        fourcc = cv2.VideoWriter_fourcc(*codec_name)
        writer = cv2.VideoWriter(str(target_file), fourcc, src_fps, (width, height))
        if not writer.isOpened():
            writer.release()
            return False, 0.0

        t_start = time.perf_counter()
        try:
            for idx, raw_frame in enumerate(frames):
                frame = raw_frame.copy()
                telem_idx = min(num_telem - 1, (idx * num_telem) // total_frames)
                telem = telemetry_list[telem_idx]
                frame_id = int(telem["frame_id"])
                frame_dets = detections_by_frame.get(frame_id, [])

                # 1. Center EO/IR tactical reticle with center gap & range ticks
                cx, cy = width // 2, height // 2
                ret_col = (224, 230, 236)
                cv2.line(frame, (cx - 24, cy), (cx - 7, cy), ret_col, 1, cv2.LINE_AA)
                cv2.line(frame, (cx + 7, cy), (cx + 24, cy), ret_col, 1, cv2.LINE_AA)
                cv2.line(frame, (cx, cy - 24), (cx, cy - 7), ret_col, 1, cv2.LINE_AA)
                cv2.line(frame, (cx, cy + 7), (cx, cy + 24), ret_col, 1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 2, ret_col, -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 30, (175, 184, 192), 1, cv2.LINE_AA)
                # Subtle viewfinder corner framing ticks
                for bx, by, dx, dy in (
                    (18, 42, 12, 12),
                    (width - 18, 42, -12, 12),
                    (18, height - 38, 12, -12),
                    (width - 18, height - 38, -12, -12),
                ):
                    cv2.line(frame, (bx, by), (bx + dx, by), (165, 172, 180), 1, cv2.LINE_AA)
                    cv2.line(frame, (bx, by), (bx, by + dy), (165, 172, 180), 1, cv2.LINE_AA)

                # 2. Crisp bounding boxes with confidence tags
                for det in frame_dets:
                    x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
                    color = _CLASS_COLORS_BGR.get(det.object_class, (220, 220, 220))
                    cls_label = det.object_class.upper().replace("_", " ")
                    label = f"{cls_label} {int(round(det.confidence * 100))}% [{det.zone_id}]"
                    _draw_tactical_bbox(frame, x1, y1, x2, y2, color, label)

                elapsed_now = max(1e-4, time.perf_counter() - t_start)
                live_fps = (idx + 1) / elapsed_now

                # 3. Top translucent NavIC telemetry bar
                top_roi = frame[0:28, 0:width]
                cv2.addWeighted(
                    np.full_like(top_roi, (12, 14, 18)),
                    0.76,
                    top_roi,
                    0.24,
                    0.0,
                    top_roi,
                )
                cv2.line(frame, (0, 28), (width, 28), (72, 78, 88), 1)
                lat_v = float(telem["lat"])
                lon_v = float(telem["lon"])
                alt_v = float(telem["alt_agl"]) + 0.4 * math.sin(idx * 0.1)
                top_hud = (
                    f"{lat_v:.4f}N {lon_v:08.4f}E | ALT {alt_v:.1f}m | "
                    f"NAVIC IRNSS L5/S LOCK | 14 SATS"
                )
                cv2.putText(
                    frame,
                    top_hud,
                    (10, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    (238, 242, 246),
                    1,
                    cv2.LINE_AA,
                )
                # Subtle live recording indicator dot
                if (idx // 12) % 2 == 0:
                    cv2.circle(frame, (width - 16, 14), 4, (68, 68, 239), -1, cv2.LINE_AA)

                # 4. Bottom translucent scrolling ISRO NavIC NMEA $GNRMC telemetry bar
                bot_roi = frame[height - 26 : height, 0:width]
                cv2.addWeighted(
                    np.full_like(bot_roi, (12, 14, 18)),
                    0.78,
                    bot_roi,
                    0.22,
                    0.0,
                    bot_roi,
                )
                cv2.line(frame, (0, height - 26), (width, height - 26), (72, 78, 88), 1)

                nmea_lat, nmea_lon = _format_nmea_latlon(lat_v, lon_v)
                sec_tick = idx % 60
                nmea_sentence = (
                    f"$GNRMC,0415{sec_tick:02d}.00,A,{nmea_lat},N,{nmea_lon},E,14.2,"
                    f"{telem['yaw']:05.1f},011226,,,A*6C  |  "
                    f"GIMBAL R:{telem['roll']:+.1f} P:{telem['pitch']:+.1f} Y:{telem['yaw']:.0f}  |  "
                    f"ISRO-DMSP EO/IR UAV-01    "
                )
                ticker_text = nmea_sentence + nmea_sentence
                scroll_px = (idx * 4) % max(1, len(nmea_sentence) * 7)

                # Clip scrolling NMEA ticker to left 470px so right FPS readout stays crisp
                ticker_area = frame[height - 24 : height - 1, 0:468].copy()
                cv2.putText(
                    ticker_area,
                    ticker_text,
                    (8 - scroll_px, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (195, 210, 220),
                    1,
                    cv2.LINE_AA,
                )
                frame[height - 24 : height - 1, 0:468] = ticker_area

                # Fixed right-side frame & FPS telemetry readout
                cv2.line(frame, (472, height - 24), (472, height - 2), (72, 78, 88), 1)
                fps_hud = f"FRM {idx + 1:03d}/{total_frames} | {live_fps:.1f} FPS"
                cv2.putText(
                    frame,
                    fps_hud,
                    (480, height - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (228, 234, 240),
                    1,
                    cv2.LINE_AA,
                )

                if idx == keyframe_idx:
                    cv2.imwrite(str(keyframe_path), frame)
                    cv2.imwrite(str(annotated_keyframe_path), frame)

                writer.write(frame)
        finally:
            writer.release()

        total_elapsed = max(1e-4, time.perf_counter() - t_start)
        if not target_file.exists() or target_file.stat().st_size < 1024:
            return False, 0.0
        return True, round(total_frames / total_elapsed, 1)

    for target_file, codec in (
        (output_path, "VP80"),
        (ANNOTATED_MP4_FALLBACK_PATH, "avc1"),
        (ANNOTATED_MP4_FALLBACK_PATH, "H264"),
        (ANNOTATED_MP4_FALLBACK_PATH, "mp4v"),
    ):
        ok, measured_fps = _render_with_codec(target_file, codec)
        if ok:
            return measured_fps, target_file

    raise RuntimeError("OpenCV failed to write annotated UAV video with VP80, avc1, H264, and mp4v.")


@lru_cache(maxsize=1)
def _check_onnx_runtime() -> str:
    """Report and memoize ONNXRuntime local edge provider readiness honestly."""
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        preferred = (
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        )
        for p in preferred:
            if p in providers:
                return f"ONNXRuntime ({p.replace('ExecutionProvider', '')} Ready)"
        if providers:
            return f"ONNXRuntime ({providers[0].replace('ExecutionProvider', '')} Ready)"
        return "ONNXRuntime (CPU Ready)"
    except Exception:
        return "OpenCV CPU (ONNXRuntime N/A)"


def _deterministic_damage_report(detections: list[DetectionRecord]) -> VisualDamageReport:
    person_count = sum(1 for d in detections if d.object_class == "person")
    blocked_count = sum(1 for d in detections if d.object_class == "road_blocked")
    damaged_count = sum(
        1 for d in detections if d.object_class in ("building_damaged", "building_destroyed")
    )
    return VisualDamageReport(
        flood_severity="Severe (Urban Inundation 1.1m - 2.4m)",
        structural_damage_summary=(
            f"UAV optical sweep confirms severe urban flooding across Pallikaranai Marsh Edge (Z3) "
            f"and Velachery Main Rd (Z1), with {person_count} stranded civilians, "
            f"{damaged_count} damaged/destroyed structures, and {blocked_count} severed arterial segments."
        ),
        visible_hazards=[
            "Submerged arterial junctions along Velachery Tank and Pallikaranai causeway",
            "Stranded civilians on low-rise rooftops and marsh embankments (Z1, Z3, Z4)",
            "Collapsed perimeter structures and debris obstructing ground rescue lanes",
            "Waterlogged vehicles blocking primary ambulance corridors",
        ],
        provider="deterministic-fallback",
    )


def _run_gemini_damage_verification(
    keyframe_path: Path,
    detections: list[DetectionRecord],
) -> VisualDamageReport:
    """Verify visual flood damage via Gemini 4 Hydrogen with instant deterministic fallback."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not keyframe_path.exists():
        return _deterministic_damage_report(detections)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        image_bytes = keyframe_path.read_bytes()
        prompt = (
            "You are an ISRO Disaster Management Support Programme (DMSP) aerial damage analyst. "
            "Analyze this annotated UAV keyframe over Velachery-Adyar, Chennai during an urban flood. "
            "Return a concise VisualDamageReport JSON with flood_severity, structural_damage_summary "
            "(2 sentences max), visible_hazards (3-4 short items), and provider='gemini-4-hydrogen'."
        )
        response = client.models.generate_content(
            model="gemini-4-hydrogen",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VisualDamageReport,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, VisualDamageReport):
            return parsed.model_copy(update={"provider": "gemini-4-hydrogen"})
        text = getattr(response, "text", None)
        if text:
            data = json.loads(text)
            data["provider"] = "gemini-4-hydrogen"
            return VisualDamageReport.model_validate(data)
    except Exception:
        pass

    return _deterministic_damage_report(detections)


@lru_cache(maxsize=8)
def _cached_monte_carlo_metrics(sample_count: int = 50, target_m: float = 10.0) -> GeorefMetrics:
    """Memoize Monte Carlo georeferencing metrics for static seed detections and telemetry."""
    seed = _load_seed()
    k_inv = _get_cached_k_inv()
    telemetry_by_frame = {int(t["frame_id"]): t for t in seed["uav_telemetry"]}
    return _evaluate_monte_carlo_georef(
        raw_detections=seed["detections"],
        telemetry_by_frame=telemetry_by_frame,
        k_inv=k_inv,
        sample_count=sample_count,
        target_m=target_m,
    )


def run_vision_georef(
    sample_count: int = 50,
    force_reencode: bool = False,
) -> VisionResponse:
    """Run full UAV pinhole georeferencing, Monte Carlo accuracy check, OpenCV annotation, and Gemini verification."""
    global _LAST_VISION_RESULT, _CACHED_VIDEO_RENDER

    source_video = ensure_sample_video()
    seed = _load_seed()
    k_inv = _get_cached_k_inv()

    telemetry_list: list[dict[str, Any]] = seed["uav_telemetry"]
    telemetry_by_frame = {int(t["frame_id"]): t for t in telemetry_list}
    raw_detections: list[dict[str, Any]] = seed["detections"]

    detections: list[DetectionRecord] = []
    detections_by_frame: dict[int, list[DetectionRecord]] = {}
    features: list[dict[str, Any]] = []

    for item in raw_detections:
        frame_id = int(item["frame_id"])
        telem = telemetry_by_frame[frame_id]
        x1, y1, x2, y2 = item["bbox"]
        u = 0.5 * (float(x1) + float(x2))
        v = 0.5 * (float(y1) + float(y2))

        lat, lon = _project_pixel_to_wgs84(
            u=u,
            v=v,
            k_inv=k_inv,
            uav_lat=float(telem["lat"]),
            uav_lon=float(telem["lon"]),
            alt_agl=float(telem["alt_agl"]),
            roll_deg=float(telem["roll"]),
            pitch_deg=float(telem["pitch"]),
            yaw_deg=float(telem["yaw"]),
        )

        rec = DetectionRecord(
            id=item["id"],
            timestamp=item["timestamp"],
            object_class=item["object_class"],
            confidence=float(item["confidence"]),
            bbox=[float(val) for val in item["bbox"]],
            lat=lat,
            lon=lon,
            severity=item["severity"],
            zone_id=item["zone_id"],
        )
        detections.append(rec)
        detections_by_frame.setdefault(frame_id, []).append(rec)

        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [rec.lon, rec.lat],
                },
                "properties": {
                    "id": rec.id,
                    "object_class": rec.object_class,
                    "bbox": rec.bbox,
                    "severity": rec.severity,
                    "zone_id": rec.zone_id,
                    "timestamp": rec.timestamp,
                    "confidence": rec.confidence,
                },
            }
        )

    georef_metrics = _cached_monte_carlo_metrics(sample_count=sample_count, target_m=10.0)

    src_stat = source_video.stat()
    src_sig = (src_stat.st_size, src_stat.st_mtime_ns)
    if (
        not force_reencode
        and _CACHED_VIDEO_RENDER is not None
        and (_CACHED_VIDEO_RENDER[0], _CACHED_VIDEO_RENDER[1]) == src_sig
        and _CACHED_VIDEO_RENDER[3].is_file()
        and KEYFRAME_PATH.is_file()
        and ANNOTATED_KEYFRAME_PATH.is_file()
    ):
        measured_fps = _CACHED_VIDEO_RENDER[2]
        encoded_video_path = _CACHED_VIDEO_RENDER[3]
    else:
        measured_fps, encoded_video_path = _annotate_uav_video(
            source_path=source_video,
            output_path=ANNOTATED_VIDEO_PATH,
            keyframe_path=KEYFRAME_PATH,
            annotated_keyframe_path=ANNOTATED_KEYFRAME_PATH,
            telemetry_list=telemetry_list,
            detections_by_frame=detections_by_frame,
        )
        _CACHED_VIDEO_RENDER = (src_sig[0], src_sig[1], measured_fps, encoded_video_path)

    edge_runtime = _check_onnx_runtime()
    damage_report = _run_gemini_damage_verification(KEYFRAME_PATH, detections)

    result = VisionResponse(
        video_url=f"/media/{encoded_video_path.name}",
        edge_runtime=edge_runtime,
        avg_fps=measured_fps,
        detections=detections,
        geojson={"type": "FeatureCollection", "features": features},
        georef_metrics=georef_metrics,
        visual_damage_report=damage_report,
    )
    if sample_count == 50:
        _LAST_VISION_RESULT = result
    return result


def export_detections_csv() -> str:
    """Export georeferenced detections as a CSV string."""
    vision = _LAST_VISION_RESULT or run_vision_georef()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["id", "timestamp", "object_class", "confidence", "lat", "lon", "severity", "zone_id", "bbox"]
    )
    for det in vision.detections:
        writer.writerow(
            [
                det.id,
                det.timestamp,
                det.object_class,
                f"{det.confidence:.2f}",
                f"{det.lat:.6f}",
                f"{det.lon:.6f}",
                det.severity,
                det.zone_id,
                json.dumps(det.bbox),
            ]
        )
    return buf.getvalue()
