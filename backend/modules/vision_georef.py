"""UAV EO/IR computer vision simulation, NavIC L5/S pinhole georeferencing, and Gemini verification."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from pydantic import JsonValue

from schemas import (
    DetectionRecord,
    GeorefMetrics,
    JsonDict,
    VisionResponse,
    VisualDamageReport,
)

logger = logging.getLogger("drishti_ops.vision")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED_PATH = DATA_DIR / "seed_mission.json"
DEFAULT_VIDEO_PATH = DATA_DIR / "sample_uav.mp4"
ANNOTATED_VIDEO_PATH = DATA_DIR / "annotated_uav.webm"
ANNOTATED_MP4_FALLBACK_PATH = DATA_DIR / "annotated_uav.mp4"
KEYFRAME_PATH = DATA_DIR / "keyframe.jpg"
ANNOTATED_KEYFRAME_PATH = DATA_DIR / "annotated_keyframe.jpg"

WGS84_RADIUS_M = 6378137.0
EARTH_MEAN_RADIUS_M = 6371000.0
DEFAULT_MC_SAMPLES = 50
DEFAULT_TARGET_MPE_M = 10.0
NAVIC_GNSS_NOISE_STD_M = 1.5
GIMBAL_JITTER_STD_DEG = 0.5
MONTE_CARLO_SEED = 42
AERIAL_CANVAS_SEED = 1337
UAV_FLIGHT_SEED = 2026
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480
VIDEO_FPS = 24
VIDEO_DURATION_SEC = 6
MIN_VALID_VIDEO_BYTES = 1024
MINUTES_PER_DEGREE = 60.0

# Camera-to-Body (NED) fixed mount rotation for a nadir-pointing UAV gimbal:
# Image +u (right) -> Body +East (y_b), +v (down) -> Body -North (-x_b), +z -> +Down (z_b)
_R_CAM_TO_BODY = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (68, 68, 239),
    "building_destroyed": (60, 76, 231),
    "road_blocked": (0, 165, 255),
    "building_damaged": (30, 144, 255),
    "vehicle": (212, 182, 6),
    "building_intact": (129, 185, 16),
}

_LAST_VISION_RESULT: VisionResponse | None = None
_CACHED_VIDEO_RENDER: tuple[int, int, float, Path] | None = None


@lru_cache(maxsize=1)
def _load_seed() -> dict[str, JsonValue]:
    """Load and memoize the static Velachery/Adyar crisis seed configuration.

    Returns:
        Parsed JSON seed dictionary.
    """
    with SEED_PATH.open("r", encoding="utf-8") as file_handle:
        data: dict[str, JsonValue] = json.load(file_handle)
        return data


@lru_cache(maxsize=1)
def _get_cached_k_inv() -> np.ndarray:
    """Compute and memoize the inverse 3x3 pinhole camera intrinsic matrix K^-1.

    Returns:
        3x3 float64 inverse intrinsic matrix.
    """
    seed = _load_seed()
    intrinsics = seed["camera_intrinsics"]
    assert isinstance(intrinsics, dict)
    k_mat = _build_intrinsic_matrix(intrinsics)
    return np.linalg.inv(k_mat)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS-84 coordinates.

    Args:
        lat1: Origin latitude in degrees.
        lon1: Origin longitude in degrees.
        lat2: Target latitude in degrees.
        lon2: Target longitude in degrees.

    Returns:
        Geodesic distance in meters.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    hav = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * EARTH_MEAN_RADIUS_M * math.atan2(
        math.sqrt(hav), math.sqrt(max(0.0, 1.0 - hav))
    )


def _build_intrinsic_matrix(intrinsics: dict[str, JsonValue]) -> np.ndarray:
    """Construct the 3x3 pinhole camera intrinsic matrix K.

    Args:
        intrinsics: Dictionary with fx, fy, cx, cy focal and principal point values.

    Returns:
        3x3 float64 camera calibration matrix.
    """
    return np.array(
        [
            [float(intrinsics["fx"]), 0.0, float(intrinsics["cx"])],  # type: ignore[arg-type]
            [0.0, float(intrinsics["fy"]), float(intrinsics["cy"])],  # type: ignore[arg-type]
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _build_rotation_body_to_ned(
    roll_deg: float, pitch_deg: float, yaw_deg: float
) -> np.ndarray:
    """Build 3D ZYX (yaw-pitch-roll) body-to-NED rotation matrix.

    Args:
        roll_deg: Gimbal roll angle in degrees.
        pitch_deg: Gimbal pitch angle in degrees.
        yaw_deg: Aircraft/gimbal heading yaw angle in degrees.

    Returns:
        3x3 orthogonal rotation matrix mapping body frame to North-East-Down.
    """
    r_rad = math.radians(roll_deg)
    p_rad = math.radians(pitch_deg)
    y_rad = math.radians(yaw_deg)

    cr, sr = math.cos(r_rad), math.sin(r_rad)
    cp, sp = math.cos(p_rad), math.sin(p_rad)
    cy, sy = math.cos(y_rad), math.sin(y_rad)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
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
    """Project image pixel (u, v) through pinhole camera onto ground plane z = -alt_agl.

    Args:
        u: Horizontal pixel coordinate.
        v: Vertical pixel coordinate.
        k_inv: Inverse 3x3 camera intrinsic matrix.
        uav_lat: UAV NavIC WGS-84 latitude in degrees.
        uav_lon: UAV NavIC WGS-84 longitude in degrees.
        alt_agl: Altitude above ground level in meters.
        roll_deg: Gimbal roll in degrees.
        pitch_deg: Gimbal pitch in degrees.
        yaw_deg: Gimbal yaw in degrees.

    Returns:
        Projected (latitude, longitude) rounded to 6 decimal places.
    """
    r_body_to_ned = _build_rotation_body_to_ned(roll_deg, pitch_deg, yaw_deg)
    r_cam_to_ned = r_body_to_ned @ _R_CAM_TO_BODY

    ray_cam = k_inv @ np.array([u, v, 1.0], dtype=np.float64)
    ray_ned = r_cam_to_ned @ ray_cam

    dz = max(1e-6, float(ray_ned[2]))
    scale_t = float(alt_agl) / dz

    dn_m = scale_t * float(ray_ned[0])
    de_m = scale_t * float(ray_ned[1])

    d_lat = math.degrees(dn_m / WGS84_RADIUS_M)
    cos_lat = max(1e-6, math.cos(math.radians(uav_lat)))
    d_lon = math.degrees(de_m / (WGS84_RADIUS_M * cos_lat))

    return round(uav_lat + d_lat, 6), round(uav_lon + d_lon, 6)


def _evaluate_monte_carlo_georef(
    raw_detections: list[JsonValue],
    telemetry_by_frame: dict[int, dict[str, JsonValue]],
    k_inv: np.ndarray,
    sample_count: int = DEFAULT_MC_SAMPLES,
    target_m: float = DEFAULT_TARGET_MPE_M,
) -> GeorefMetrics:
    """Evaluate pinhole georeferencing CEP under NavIC L5/S and gimbal jitter noise.

    Args:
        raw_detections: Seed detection dictionaries with bounding boxes.
        telemetry_by_frame: Frame-indexed UAV telemetry dictionary.
        k_inv: Inverse camera intrinsic matrix.
        sample_count: Number of Monte Carlo trials.
        target_m: Maximum allowable mean positioning error in meters.

    Returns:
        GeorefMetrics containing mean error, RMSE, max error, and pass rate.
    """
    rng = np.random.default_rng(MONTE_CARLO_SEED)
    errors_m: list[float] = []

    for idx in range(sample_count):
        item = raw_detections[idx % len(raw_detections)]
        assert isinstance(item, dict)
        telem = telemetry_by_frame[int(item["frame_id"])]  # type: ignore[arg-type]
        bbox = item["bbox"]
        assert isinstance(bbox, list)
        u_px = 0.5 * (float(bbox[0]) + float(bbox[2]))  # type: ignore[arg-type]
        v_px = 0.5 * (float(bbox[1]) + float(bbox[3]))  # type: ignore[arg-type]

        base_lat = float(telem["lat"])  # type: ignore[arg-type]
        base_lon = float(telem["lon"])  # type: ignore[arg-type]
        alt_agl = float(telem["alt_agl"])  # type: ignore[arg-type]
        roll_deg = float(telem["roll"])  # type: ignore[arg-type]
        pitch_deg = float(telem["pitch"])  # type: ignore[arg-type]
        yaw_deg = float(telem["yaw"])  # type: ignore[arg-type]

        true_lat, true_lon = _project_pixel_to_wgs84(
            u=u_px,
            v=v_px,
            k_inv=k_inv,
            uav_lat=base_lat,
            uav_lon=base_lon,
            alt_agl=alt_agl,
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
        )

        gnss_dn = float(rng.normal(0.0, NAVIC_GNSS_NOISE_STD_M))
        gnss_de = float(rng.normal(0.0, NAVIC_GNSS_NOISE_STD_M))
        d_roll = float(rng.normal(0.0, GIMBAL_JITTER_STD_DEG))
        d_pitch = float(rng.normal(0.0, GIMBAL_JITTER_STD_DEG))
        d_yaw = float(rng.normal(0.0, GIMBAL_JITTER_STD_DEG))

        cos_lat = max(1e-6, math.cos(math.radians(base_lat)))
        noisy_lat = base_lat + math.degrees(gnss_dn / WGS84_RADIUS_M)
        noisy_lon = base_lon + math.degrees(gnss_de / (WGS84_RADIUS_M * cos_lat))

        est_lat, est_lon = _project_pixel_to_wgs84(
            u=u_px,
            v=v_px,
            k_inv=k_inv,
            uav_lat=noisy_lat,
            uav_lon=noisy_lon,
            alt_agl=alt_agl,
            roll_deg=roll_deg + d_roll,
            pitch_deg=pitch_deg + d_pitch,
            yaw_deg=yaw_deg + d_yaw,
        )
        errors_m.append(_haversine_m(true_lat, true_lon, est_lat, est_lon))

    arr = np.array(errors_m, dtype=np.float64)
    return GeorefMetrics(
        mean_error_m=round(float(np.mean(arr)), 2),
        rmse_m=round(float(np.sqrt(np.mean(arr ** 2))), 2),
        max_error_m=round(float(np.max(arr)), 2),
        within_10m_pct=round(float(100.0 * np.sum(arr <= target_m) / len(arr)), 1),
        target_m=target_m,
        sample_count=sample_count,
    )


def _render_flood_water_layer(
    canvas: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Composite muddy floodwater basins onto the urban ground canvas.

    Args:
        canvas: Base uint8 BGR terrain image.
        rng: Deterministic NumPy random generator.

    Returns:
        Tuple of (composited canvas, binary water_mask, blurred water_mask, muddy_water RGB).
    """
    canvas_h, canvas_w = canvas.shape[:2]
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
            [[0, 0], [210, 0], [260, 75], [220, 155], [135, 190], [45, 165], [0, 130]],
            dtype=np.int32,
        ),
        np.array(
            [[515, 135], [645, 115], [760, 155], [785, 225], [670, 255], [535, 220]],
            dtype=np.int32,
        ),
    ]
    for poly in flood_polys:
        cv2.fillPoly(water_mask, [poly], 255)

    water_mask_blur = cv2.GaussianBlur(water_mask, (17, 17), 5.0)
    water_alpha = (water_mask_blur.astype(np.float32) / 255.0)[:, :, None]

    silt_a = cv2.GaussianBlur(
        rng.normal(0.0, 18.0, (canvas_h // 6, canvas_w // 6)).astype(np.float32), (0, 0), 4.0
    )
    silt_a = cv2.resize(silt_a, (canvas_w, canvas_h), interpolation=cv2.INTER_CUBIC)
    silt_b = cv2.GaussianBlur(
        rng.normal(0.0, 9.0, (canvas_h // 2, canvas_w // 2)).astype(np.float32), (0, 0), 2.0
    )
    silt_b = cv2.resize(silt_b, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)

    muddy_water = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    muddy_water[:, :, 0] = 46.0 + silt_a * 0.45 + silt_b * 0.35
    muddy_water[:, :, 1] = 66.0 + silt_a * 0.65 + silt_b * 0.45
    muddy_water[:, :, 2] = 74.0 + silt_a * 0.72 + silt_b * 0.50
    muddy_water = np.clip(muddy_water, 22, 138)

    blended = np.clip(
        canvas.astype(np.float32) * (1.0 - water_alpha) + muddy_water * water_alpha, 0, 255
    ).astype(np.uint8)
    return blended, water_mask, water_mask_blur, muddy_water


def _render_road_corridors(
    canvas: np.ndarray,
    water_mask_blur: np.ndarray,
    muddy_water: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw multi-lane Velachery arterial roads and submerged causeway sections.

    Args:
        canvas: Current uint8 BGR scene canvas.
        water_mask_blur: Feathered flood mask for submerged road blending.
        muddy_water: Float32 BGR silt water texture.
        rng: Deterministic NumPy random generator.

    Returns:
        Updated uint8 BGR canvas with roads and lane markings.
    """
    canvas_h, canvas_w = canvas.shape[:2]
    asphalt_layer = canvas.copy()
    cv2.line(asphalt_layer, (0, 215), (canvas_w, 228), (52, 54, 58), 46, cv2.LINE_AA)
    cv2.line(asphalt_layer, (392, 0), (414, canvas_h), (50, 52, 56), 44, cv2.LINE_AA)
    cv2.line(asphalt_layer, (140, 220), (165, 580), (55, 57, 61), 22, cv2.LINE_AA)

    road_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.line(road_mask, (0, 215), (canvas_w, 228), 255, 46)
    cv2.line(road_mask, (392, 0), (414, canvas_h), 255, 44)
    cv2.line(road_mask, (140, 220), (165, 580), 255, 22)

    grain = rng.normal(0.0, 5.5, (canvas_h, canvas_w, 1)).astype(np.float32)
    textured = np.clip(asphalt_layer.astype(np.float32) + grain, 28, 120).astype(np.uint8)
    canvas = np.where(road_mask[:, :, None] > 0, textured, canvas)

    for p1, p2, col in (
        ((0, 193), (canvas_w, 206), (112, 116, 120)),
        ((0, 237), (canvas_w, 250), (112, 116, 120)),
        ((0, 215), (canvas_w, 228), (76, 126, 148)),
        ((371, 0), (393, canvas_h), (110, 114, 118)),
        ((413, 0), (435, canvas_h), (110, 114, 118)),
        ((392, 0), (414, canvas_h), (76, 126, 148)),
    ):
        cv2.line(canvas, p1, p2, col, 2, cv2.LINE_AA)

    for x_pos in range(16, canvas_w, 34):
        if 368 <= x_pos <= 436:
            continue
        y_mid = int(215 + (x_pos / canvas_w) * 13)
        cv2.line(canvas, (x_pos, y_mid - 11), (x_pos + 16, y_mid - 11), (172, 176, 180), 1, cv2.LINE_AA)
        cv2.line(canvas, (x_pos, y_mid + 11), (x_pos + 16, y_mid + 11), (172, 176, 180), 1, cv2.LINE_AA)

    for y_pos in range(16, canvas_h, 34):
        if 190 <= y_pos <= 254:
            continue
        x_mid = int(392 + (y_pos / canvas_h) * 22)
        cv2.line(canvas, (x_mid - 11, y_pos), (x_mid - 11, y_pos + 16), (172, 176, 180), 1, cv2.LINE_AA)
        cv2.line(canvas, (x_mid + 11, y_pos), (x_mid + 11, y_pos + 16), (172, 176, 180), 1, cv2.LINE_AA)

    submerge_mask = (water_mask_blur > 120) & (road_mask > 0)
    submerge_alpha = np.where(submerge_mask, 0.72, 0.0).astype(np.float32)[:, :, None]
    return np.clip(
        canvas.astype(np.float32) * (1.0 - submerge_alpha) + muddy_water * submerge_alpha, 0, 255
    ).astype(np.uint8)


def _render_rooftops_and_canopy(canvas: np.ndarray, rng: np.random.Generator) -> None:
    """Draw concrete rooftops, structural rubble, and marsh tree clusters in place.

    Args:
        canvas: Mutable uint8 BGR scene canvas.
        rng: Deterministic NumPy random generator.
    """
    canvas_h, canvas_w = canvas.shape[:2]
    buildings = (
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
    )
    for x1, y1, x2, y2, color, damaged in buildings:
        shadow_roi = canvas[y1 + 7 : min(canvas_h, y2 + 9), x1 + 7 : min(canvas_w, x2 + 9)]
        if shadow_roi.size > 0:
            canvas[y1 + 7 : min(canvas_h, y2 + 9), x1 + 7 : min(canvas_w, x2 + 9)] = (
                shadow_roi.astype(np.float32) * 0.56
            ).astype(np.uint8)

        roof_h, roof_w = y2 - y1, x2 - x1
        roof = np.full((roof_h, roof_w, 3), color, dtype=np.float32)
        roof += rng.normal(0.0, 6.0, (roof_h, roof_w, 1)).astype(np.float32)
        canvas[y1:y2, x1:x2] = np.clip(roof, 35, 185).astype(np.uint8)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (146, 150, 154), 2)
        cv2.rectangle(canvas, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (78, 82, 86), 1)
        cv2.rectangle(canvas, (x1 + 10, y1 + 10), (x1 + 30, y1 + 26), (92, 96, 102), -1)
        cv2.circle(canvas, (x2 - 16, y1 + 16), 5, (140, 116, 86), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x2 - 28, y1 + 16), 4, (165, 168, 170), -1, cv2.LINE_AA)

        if damaged:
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

    canopy_centers = (
        (85, 185), (112, 198), (345, 265), (448, 172),
        (522, 168), (620, 245), (710, 355), (185, 378),
    )
    for cx, cy in canopy_centers:
        for _ in range(6):
            ox, oy = int(rng.integers(-14, 15)), int(rng.integers(-12, 13))
            rad = int(rng.integers(7, 13))
            cv2.circle(canvas, (cx + ox, cy + oy), rad, (42, 62, 46), -1, cv2.LINE_AA)


@lru_cache(maxsize=2)
def _build_chennai_aerial_canvas(
    canvas_w: int = 800,
    canvas_h: int = 620,
) -> tuple[np.ndarray, np.ndarray]:
    """Build and memoize a photorealistic aerial EO/IR Chennai flood scene and water mask.

    Args:
        canvas_w: Scene width in pixels.
        canvas_h: Scene height in pixels.

    Returns:
        Tuple of (BGR scene canvas, uint8 binary water mask).
    """
    rng = np.random.default_rng(AERIAL_CANVAS_SEED)
    base = np.full((canvas_h, canvas_w, 3), (58, 66, 70), dtype=np.float32)
    coarse = cv2.GaussianBlur(
        rng.normal(0.0, 14.0, (canvas_h // 4, canvas_w // 4)).astype(np.float32), (0, 0), 3.0
    )
    coarse = cv2.resize(coarse, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
    fine = rng.normal(0.0, 4.0, (canvas_h, canvas_w)).astype(np.float32)
    for ch in range(3):
        base[:, :, ch] += coarse * (0.85 + 0.1 * ch) + fine

    canvas = np.clip(base, 18, 235).astype(np.uint8)
    canvas, water_mask, water_mask_blur, muddy_water = _render_flood_water_layer(canvas, rng)
    canvas = _render_road_corridors(canvas, water_mask_blur, muddy_water, rng)
    _render_rooftops_and_canopy(canvas, rng)
    return canvas, water_mask


def ensure_sample_video(video_path: Path | None = None, force: bool = False) -> Path:
    """Generate a 6-second 640x480 EO/IR Chennai flood UAV simulation clip if absent.

    Args:
        video_path: Optional override path for the generated MP4 clip.
        force: Regenerate video even when valid cached clip exists.

    Returns:
        Filesystem Path to the generated UAV video file.
    """
    target = video_path or DEFAULT_VIDEO_PATH
    marker_path = target.with_suffix(".eoir_v2")
    if (
        not force
        and target.exists()
        and target.stat().st_size > MIN_VALID_VIDEO_BYTES
        and marker_path.exists()
    ):
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    width, height = VIDEO_WIDTH, VIDEO_HEIGHT
    total_frames = VIDEO_DURATION_SEC * VIDEO_FPS

    canvas, water_mask = _build_chennai_aerial_canvas(800, 620)
    canvas_h, canvas_w = canvas.shape[:2]

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx_coord = (xx - width * 0.5) / (width * 0.5)
    ny_coord = (yy - height * 0.5) / (height * 0.5)
    vignette = np.clip(1.0 - 0.30 * (nx_coord * nx_coord + ny_coord * ny_coord), 0.66, 1.0)[
        :, :, None
    ]

    wx_grid, wy_grid = xx * 0.085, yy * 0.14
    rng = np.random.default_rng(UAV_FLIGHT_SEED)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, float(VIDEO_FPS), (width, height))

    try:
        for frame_idx in range(total_frames):
            progress = frame_idx / max(1, total_frames - 1)
            x0 = int(round(40 + progress * (canvas_w - width - 80) + 4.0 * math.sin(frame_idx * 0.09)))
            y0 = int(round(35 + progress * (canvas_h - height - 70) + 3.0 * math.cos(frame_idx * 0.07)))
            x0 = max(0, min(canvas_w - width, x0))
            y0 = max(0, min(canvas_h - height, y0))

            crop = canvas[y0 : y0 + height, x0 : x0 + width].astype(np.float32)
            wmask = water_mask[y0 : y0 + height, x0 : x0 + width] > 0

            phase = frame_idx * 0.22
            wave = np.sin(wx_grid + wy_grid * 0.6 + phase) + 0.55 * np.sin(
                wx_grid * 1.7 - wy_grid * 0.9 + phase * 1.35
            )
            ripple = (wave * 5.2).astype(np.float32)
            crop[:, :, 0] += np.where(wmask, ripple * 0.75, 0.0)
            crop[:, :, 1] += np.where(wmask, ripple * 0.95, 0.0)
            crop[:, :, 2] += np.where(wmask, ripple * 1.05, 0.0)

            grain = rng.normal(0.0, 2.8, (height, width, 1)).astype(np.float32)
            frame = np.clip(crop * vignette + grain, 0, 255).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    marker_path.write_text("eoir-v2", encoding="utf-8")
    return target


def _format_nmea_latlon(lat: float, lon: float) -> tuple[str, str]:
    """Convert decimal WGS-84 coordinates into NMEA 0183 DDMM.MMMM / DDDMM.MMMM strings.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.

    Returns:
        Tuple of (nmea_lat, nmea_lon) strings.
    """
    lat_deg = int(abs(lat))
    lat_min = (abs(lat) - lat_deg) * MINUTES_PER_DEGREE
    lon_deg = int(abs(lon))
    lon_min = (abs(lon) - lon_deg) * MINUTES_PER_DEGREE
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
    """Draw an EO/IR corner-bracket bounding box and translucent confidence pill.

    Args:
        frame: Mutable BGR video frame.
        x1: Left coordinate in pixels.
        y1: Top coordinate in pixels.
        x2: Right coordinate in pixels.
        y2: Bottom coordinate in pixels.
        color: BGR tuple for border and bracket stroke.
        label: Class and confidence caption string.
    """
    height, width = frame.shape[:2]
    x1, y1 = max(2, min(width - 3, x1)), max(32, min(height - 32, y1))
    x2, y2 = max(x1 + 6, min(width - 2, x2)), max(y1 + 6, min(height - 30, y2))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    corner = max(6, min(14, (x2 - x1) // 4, (y2 - y1) // 4))
    for p_start, p_end in (
        ((x1, y1), (x1 + corner, y1)),
        ((x1, y1), (x1, y1 + corner)),
        ((x2, y1), (x2 - corner, y1)),
        ((x2, y1), (x2, y1 + corner)),
        ((x1, y2), (x1 + corner, y2)),
        ((x1, y2), (x1, y2 - corner)),
        ((x2, y2), (x2 - corner, y2)),
        ((x2, y2), (x2, y2 - corner)),
    ):
        cv2.line(frame, p_start, p_end, color, 2, cv2.LINE_AA)

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
    tag_x1 = x1
    tag_y2 = max(34 + th + 6, y1 - 3)
    tag_y1 = max(32, tag_y2 - th - 6)
    tag_x2 = min(width - 2, tag_x1 + tw + 10)

    roi = frame[tag_y1:tag_y2, tag_x1:tag_x2]
    if roi.size > 0:
        overlay = np.full_like(roi, (14, 16, 20))
        cv2.addWeighted(overlay, 0.78, roi, 0.22, 0.0, roi)
    cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x2, tag_y2), color, 1, cv2.LINE_AA)
    cv2.putText(
        frame, label, (tag_x1 + 5, tag_y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 244, 248), 1, cv2.LINE_AA
    )


def _draw_hud_overlays(
    frame: np.ndarray,
    telem: dict[str, JsonValue],
    frame_dets: list[DetectionRecord],
    frame_idx: int,
    total_frames: int,
    live_fps: float,
) -> None:
    """Render EO/IR center reticle, detection boxes, and NavIC $GNRMC telemetry bars.

    Args:
        frame: Mutable BGR video frame.
        telem: Telemetry dictionary for current frame slice.
        frame_dets: Active detections in current slice.
        frame_idx: Zero-based frame index.
        total_frames: Total frame count in video clip.
        live_fps: Measured encoding throughput in frames per second.
    """
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    ret_col = (224, 230, 236)

    for p1, p2 in (
        ((cx - 24, cy), (cx - 7, cy)),
        ((cx + 7, cy), (cx + 24, cy)),
        ((cx, cy - 24), (cx, cy - 7)),
        ((cx, cy + 7), (cx, cy + 24)),
    ):
        cv2.line(frame, p1, p2, ret_col, 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 2, ret_col, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 30, (175, 184, 192), 1, cv2.LINE_AA)

    for bx, by, dx, dy in (
        (18, 42, 12, 12),
        (width - 18, 42, -12, 12),
        (18, height - 38, 12, -12),
        (width - 18, height - 38, -12, -12),
    ):
        cv2.line(frame, (bx, by), (bx + dx, by), (165, 172, 180), 1, cv2.LINE_AA)
        cv2.line(frame, (bx, by), (bx, by + dy), (165, 172, 180), 1, cv2.LINE_AA)

    for det in frame_dets:
        x1, y1, x2, y2 = [int(round(val)) for val in det.bbox]
        color = _CLASS_COLORS_BGR.get(det.object_class, (220, 220, 220))
        cls_label = det.object_class.upper().replace("_", " ")
        label = f"{cls_label} {int(round(det.confidence * 100))}% [{det.zone_id}]"
        _draw_tactical_bbox(frame, x1, y1, x2, y2, color, label)

    top_roi = frame[0:28, 0:width]
    cv2.addWeighted(np.full_like(top_roi, (12, 14, 18)), 0.76, top_roi, 0.24, 0.0, top_roi)
    cv2.line(frame, (0, 28), (width, 28), (72, 78, 88), 1)

    lat_v = float(telem["lat"])  # type: ignore[arg-type]
    lon_v = float(telem["lon"])  # type: ignore[arg-type]
    alt_v = float(telem["alt_agl"]) + 0.4 * math.sin(frame_idx * 0.1)  # type: ignore[arg-type]
    roll_v = float(telem["roll"])  # type: ignore[arg-type]
    pitch_v = float(telem["pitch"])  # type: ignore[arg-type]
    yaw_v = float(telem["yaw"])  # type: ignore[arg-type]

    top_hud = f"{lat_v:.4f}N {lon_v:08.4f}E | ALT {alt_v:.1f}m | NAVIC IRNSS L5/S LOCK | 14 SATS"
    cv2.putText(frame, top_hud, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (238, 242, 246), 1, cv2.LINE_AA)
    if (frame_idx // 12) % 2 == 0:
        cv2.circle(frame, (width - 16, 14), 4, (68, 68, 239), -1, cv2.LINE_AA)

    bot_roi = frame[height - 26 : height, 0:width]
    cv2.addWeighted(np.full_like(bot_roi, (12, 14, 18)), 0.78, bot_roi, 0.22, 0.0, bot_roi)
    cv2.line(frame, (0, height - 26), (width, height - 26), (72, 78, 88), 1)

    nmea_lat, nmea_lon = _format_nmea_latlon(lat_v, lon_v)
    sec_tick = frame_idx % 60
    nmea_sentence = (
        f"$GNRMC,0415{sec_tick:02d}.00,A,{nmea_lat},N,{nmea_lon},E,14.2,"
        f"{yaw_v:05.1f},011226,,,A*6C  |  "
        f"GIMBAL R:{roll_v:+.1f} P:{pitch_v:+.1f} Y:{yaw_v:.0f}  |  ISRO-DMSP EO/IR UAV-01    "
    )
    ticker_text = nmea_sentence + nmea_sentence
    scroll_px = (frame_idx * 4) % max(1, len(nmea_sentence) * 7)

    ticker_area = frame[height - 24 : height - 1, 0:468].copy()
    cv2.putText(
        ticker_area, ticker_text, (8 - scroll_px, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 210, 220), 1, cv2.LINE_AA
    )
    frame[height - 24 : height - 1, 0:468] = ticker_area

    cv2.line(frame, (472, height - 24), (472, height - 2), (72, 78, 88), 1)
    fps_hud = f"FRM {frame_idx + 1:03d}/{total_frames} | {live_fps:.1f} FPS"
    cv2.putText(
        frame, fps_hud, (480, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (228, 234, 240), 1, cv2.LINE_AA
    )


def _annotate_uav_video(
    source_path: Path,
    output_path: Path,
    keyframe_path: Path,
    annotated_keyframe_path: Path,
    telemetry_list: list[dict[str, JsonValue]],
    detections_by_frame: dict[int, list[DetectionRecord]],
) -> tuple[float, Path]:
    """Annotate UAV video stream with tactical HUD and encode browser-compatible WebM/MP4.

    Args:
        source_path: Raw simulated UAV video path.
        output_path: Preferred WebM output path.
        keyframe_path: Output JPEG path for Gemini multimodal verification.
        annotated_keyframe_path: Output JPEG poster path for frontend video player.
        telemetry_list: Ordered telemetry frames.
        detections_by_frame: Georeferenced detections grouped by frame_id.

    Returns:
        Tuple of (measured_fps, encoded_video_path).
    """
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source UAV video: {source_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or VIDEO_WIDTH
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or VIDEO_HEIGHT
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(VIDEO_FPS)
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

    best_telem_idx = max(
        range(len(telemetry_list)),
        key=lambda idx: (
            len(detections_by_frame.get(int(telemetry_list[idx]["frame_id"]), [])),  # type: ignore[arg-type]
            sum(
                1
                for det in detections_by_frame.get(int(telemetry_list[idx]["frame_id"]), [])  # type: ignore[arg-type]
                if det.severity == "critical"
            ),
        ),
    )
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
                frame_id = int(telem["frame_id"])  # type: ignore[arg-type]
                live_fps = (idx + 1) / max(1e-4, time.perf_counter() - t_start)

                _draw_hud_overlays(
                    frame=frame,
                    telem=telem,
                    frame_dets=detections_by_frame.get(frame_id, []),
                    frame_idx=idx,
                    total_frames=total_frames,
                    live_fps=live_fps,
                )

                if idx == keyframe_idx:
                    cv2.imwrite(str(keyframe_path), frame)
                    cv2.imwrite(str(annotated_keyframe_path), frame)
                writer.write(frame)
        finally:
            writer.release()

        total_elapsed = max(1e-4, time.perf_counter() - t_start)
        if not target_file.exists() or target_file.stat().st_size < MIN_VALID_VIDEO_BYTES:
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

    raise RuntimeError("OpenCV failed to encode UAV video with VP80, avc1, H264, and mp4v.")


@lru_cache(maxsize=1)
def _check_onnx_runtime() -> str:
    """Inspect and memoize local ONNXRuntime execution provider availability.

    Returns:
        Human-readable runtime status label.
    """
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
        for prov in preferred:
            if prov in providers:
                return f"ONNXRuntime ({prov.replace('ExecutionProvider', '')} Ready)"
        if providers:
            return f"ONNXRuntime ({providers[0].replace('ExecutionProvider', '')} Ready)"
        return "ONNXRuntime (CPU Ready)"
    except (ImportError, RuntimeError, OSError) as exc:
        logger.debug("ONNXRuntime unavailable (%s); falling back to OpenCV CPU.", exc)
        return "OpenCV CPU (ONNXRuntime N/A)"


def _deterministic_damage_report(detections: list[DetectionRecord]) -> VisualDamageReport:
    """Synthesize a deterministic ISRO DMSP visual damage report when offline.

    Args:
        detections: Georeferenced UAV detections across crisis zones.

    Returns:
        Deterministic VisualDamageReport instance.
    """
    person_count = sum(1 for det in detections if det.object_class == "person")
    blocked_count = sum(1 for det in detections if det.object_class == "road_blocked")
    damaged_count = sum(
        1 for det in detections if det.object_class in ("building_damaged", "building_destroyed")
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
    """Verify visual flood damage via Gemini 4 Hydrogen with deterministic fallback.

    Args:
        keyframe_path: Annotated JPEG keyframe path.
        detections: Georeferenced detections for fallback synthesis.

    Returns:
        Validated VisualDamageReport from Gemini or deterministic fallback.
    """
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
        if isinstance(text, str) and text.strip():
            data = json.loads(text)
            if isinstance(data, dict):
                data["provider"] = "gemini-4-hydrogen"
                return VisualDamageReport.model_validate(data)
    except (ImportError, ValueError, KeyError, OSError, RuntimeError) as exc:
        logger.warning(
            "Gemini damage verification unavailable (%s); using deterministic fallback.",
            type(exc).__name__,
        )

    return _deterministic_damage_report(detections)


@lru_cache(maxsize=8)
def _cached_monte_carlo_metrics(
    sample_count: int = DEFAULT_MC_SAMPLES,
    target_m: float = DEFAULT_TARGET_MPE_M,
) -> GeorefMetrics:
    """Memoize Monte Carlo georeferencing metrics for static seed detections.

    Args:
        sample_count: Number of Monte Carlo noise trials.
        target_m: Target CEP threshold in meters.

    Returns:
        GeorefMetrics summary.
    """
    seed = _load_seed()
    k_inv = _get_cached_k_inv()
    raw_telem = seed["uav_telemetry"]
    raw_dets = seed["detections"]
    assert isinstance(raw_telem, list) and isinstance(raw_dets, list)
    telemetry_by_frame = {
        int(t["frame_id"]): t for t in raw_telem if isinstance(t, dict)  # type: ignore[arg-type]
    }
    return _evaluate_monte_carlo_georef(
        raw_detections=raw_dets,
        telemetry_by_frame=telemetry_by_frame,
        k_inv=k_inv,
        sample_count=sample_count,
        target_m=target_m,
    )


def run_vision_georef(
    sample_count: int = DEFAULT_MC_SAMPLES,
    force_reencode: bool = False,
) -> VisionResponse:
    """Execute UAV pinhole georeferencing, Monte Carlo CEP check, and Gemini verification.

    Args:
        sample_count: Monte Carlo sample count for georeferencing accuracy verification.
        force_reencode: Force re-encoding of the annotated UAV WebM stream.

    Returns:
        Complete VisionResponse with georeferenced detections and accuracy metrics.
    """
    global _LAST_VISION_RESULT, _CACHED_VIDEO_RENDER

    source_video = ensure_sample_video()
    seed = _load_seed()
    k_inv = _get_cached_k_inv()

    raw_telem = seed["uav_telemetry"]
    raw_detections = seed["detections"]
    assert isinstance(raw_telem, list) and isinstance(raw_detections, list)

    telemetry_list = [t for t in raw_telem if isinstance(t, dict)]
    telemetry_by_frame = {int(t["frame_id"]): t for t in telemetry_list}  # type: ignore[arg-type]

    detections: list[DetectionRecord] = []
    detections_by_frame: dict[int, list[DetectionRecord]] = {}
    features: list[JsonValue] = []

    for item in raw_detections:
        if not isinstance(item, dict):
            continue
        frame_id = int(item["frame_id"])  # type: ignore[arg-type]
        telem = telemetry_by_frame[frame_id]
        raw_bbox = item["bbox"]
        assert isinstance(raw_bbox, list)
        bbox_floats = [float(val) for val in raw_bbox if isinstance(val, (int, float))]

        u_px = 0.5 * (bbox_floats[0] + bbox_floats[2])
        v_px = 0.5 * (bbox_floats[1] + bbox_floats[3])

        lat, lon = _project_pixel_to_wgs84(
            u=u_px,
            v=v_px,
            k_inv=k_inv,
            uav_lat=float(telem["lat"]),  # type: ignore[arg-type]
            uav_lon=float(telem["lon"]),  # type: ignore[arg-type]
            alt_agl=float(telem["alt_agl"]),  # type: ignore[arg-type]
            roll_deg=float(telem["roll"]),  # type: ignore[arg-type]
            pitch_deg=float(telem["pitch"]),  # type: ignore[arg-type]
            yaw_deg=float(telem["yaw"]),  # type: ignore[arg-type]
        )

        rec = DetectionRecord(
            id=str(item["id"]),
            timestamp=str(item["timestamp"]),
            object_class=str(item["object_class"]),  # type: ignore[arg-type]
            confidence=float(item["confidence"]),  # type: ignore[arg-type]
            bbox=bbox_floats,
            lat=lat,
            lon=lon,
            severity=str(item["severity"]),  # type: ignore[arg-type]
            zone_id=str(item["zone_id"]),
        )
        detections.append(rec)
        detections_by_frame.setdefault(frame_id, []).append(rec)

        bbox_json: list[JsonValue] = [float(val) for val in rec.bbox]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [rec.lon, rec.lat]},
                "properties": {
                    "id": rec.id,
                    "object_class": rec.object_class,
                    "bbox": bbox_json,
                    "severity": rec.severity,
                    "zone_id": rec.zone_id,
                    "timestamp": rec.timestamp,
                    "confidence": rec.confidence,
                },
            }
        )

    georef_metrics = _cached_monte_carlo_metrics(
        sample_count=sample_count, target_m=DEFAULT_TARGET_MPE_M
    )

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

    geojson_fc: JsonDict = {"type": "FeatureCollection", "features": features}
    result = VisionResponse(
        video_url=f"/media/{encoded_video_path.name}",
        edge_runtime=_check_onnx_runtime(),
        avg_fps=measured_fps,
        detections=detections,
        geojson=geojson_fc,
        georef_metrics=georef_metrics,
        visual_damage_report=_run_gemini_damage_verification(KEYFRAME_PATH, detections),
    )
    if sample_count == DEFAULT_MC_SAMPLES:
        _LAST_VISION_RESULT = result
    return result


def export_detections_csv() -> str:
    """Serialize georeferenced UAV detections as an RFC 4180 CSV string.

    Returns:
        CSV string containing header row and all georeferenced detection rows.
    """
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
