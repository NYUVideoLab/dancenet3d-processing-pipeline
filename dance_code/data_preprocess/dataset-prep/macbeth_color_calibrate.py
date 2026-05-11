#!/usr/bin/env python3
"""
Macbeth ColorChecker Color Calibration V3 — Orientation-Aware Detection + Multi-Take

Fixes v1/v2 problems:
  1. Orientation-aware chart detection (fixes camera 0406 upside-down issue)
  2. Improved frame scoring with sharpness, rectangularity, exposure quality
  3. Multi-take support — scans multiple input directories
  4. Coarse+fine frame scanning for ~14x speedup
  5. Enhanced visualization and cross-camera diagnostics

Uses v2's hybrid tonal + root-polynomial CCM correction (proven effective).
Maps all cameras to standard Macbeth sRGB D65 reference for absolute consistency.

Usage:
    python macbeth_color_calibrate_v3.py \
        --input_dirs /path/to/take1 /path/to/take2 \
        --output_dir /path/to/color_lut \
        --test_output_dir /path/to/test/output \
        --max_detections 15 \
        --visualize \
        --debug_orientation
"""

import os
import sys
import re
import argparse
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --- Reuse from v1 ---
from macbeth_color_calibrate import (
    MACBETH_SRGB_D65,
    GRAY_PATCH_INDICES,
    COLOR_PATCH_INDICES,
    MACBETH_ROWS,
    MACBETH_COLS,
    PATCH_SIZE,
    extract_patch_colors,
    rgb_to_lab,
    delta_e_2000,
    compute_delta_e_error,
    ransac_filter_patches_per_patch,
    create_identity_lut,
)

# --- Reuse from v2 ---
from macbeth_color_calibrate_v2 import (
    fit_tonal_curves,
    apply_tonal_curves,
    validate_tonal_curves,
    build_root_poly_basis,
    fit_polynomial_ccm,
    hybrid_correction_pipeline,
    create_hybrid_lut,
    apply_hybrid_to_image,
)

# --- Utils ---
from utils.color_calibration import save_cube_lut
from utils.prepare_data import read_color_image


# =============================================================================
# 1. Orientation-Aware Chart Detection
# =============================================================================

def _rotate_box_corners(box: np.ndarray, rotation: int) -> np.ndarray:
    """
    Cyclically rotate the 4 box corners by `rotation` positions.

    Args:
        box: (4, 2) array of corner coordinates
        rotation: 0, 1, 2, or 3

    Returns:
        Rotated (4, 2) array
    """
    pts = np.array(box, dtype=np.float32)
    if rotation == 0:
        return pts
    # Roll the points array
    return np.roll(pts, -rotation, axis=0)


def orientation_match_score(colors_24: np.ndarray) -> float:
    """
    Score how well 24 extracted patch colors match known Macbeth properties.

    Higher score = more likely correct orientation.
    Max possible score = 100.

    Scoring breakdown:
      - Gray ramp monotonicity (patches 18→23 white→black): 30 pts
      - Delta E to standard reference (lower = better):     25 pts
      - Known hue checks (red, blue, cyan, green, yellow):  20 pts
      - White/black absolute levels:                        15 pts
      - Skin tone warmth (patches 0,1 have R > B):          10 pts

    Args:
        colors_24: (24, 3) array of extracted patch colors [0, 1]

    Returns:
        Score in [0, 100]
    """
    score = 0.0

    # --- Gray ramp monotonicity (30 pts) ---
    gray_lums = np.array([colors_24[i].mean() for i in GRAY_PATCH_INDICES])
    # Patches 18→23 should go white (bright) → black (dark), i.e., monotonically decreasing
    n_decreasing = sum(
        1 for i in range(len(gray_lums) - 1) if gray_lums[i] > gray_lums[i + 1]
    )
    # 5 comparisons (6 gray patches), each worth 6 pts
    score += n_decreasing * 6.0

    # --- Delta E to standard reference (25 pts) ---
    ref = MACBETH_SRGB_D65
    mean_de, _, _ = compute_delta_e_error(colors_24, ref)
    # Lower Delta E = better. A perfect match gives ~25, terrible gives ~0.
    # Typical range: good orientation ~8-15 dE, bad orientation ~25-50 dE
    # Map: dE=5 → 25 pts, dE=15 → 15 pts, dE=30 → 5 pts, dE=50 → 0 pts
    de_score = max(0.0, 25.0 - (mean_de - 5.0) * (25.0 / 45.0))
    score += min(de_score, 25.0)

    # --- Known hue checks (20 pts, 4 pts each for 5 checks) ---
    # Red patch (14): R should dominate
    red = colors_24[14]
    if red[0] > red[1] and red[0] > red[2]:
        score += 4.0

    # Blue patch (12): B should dominate
    blue = colors_24[12]
    if blue[2] > blue[0] and blue[2] > blue[1]:
        score += 4.0

    # Cyan patch (17): G and B should be high, R low
    cyan = colors_24[17]
    if cyan[2] > cyan[0] and cyan[1] > cyan[0]:
        score += 4.0

    # Green patch (13): G should be significant
    green = colors_24[13]
    if green[1] > green[0] and green[1] > green[2]:
        score += 4.0

    # Yellow patch (15): R and G high, B low
    yellow = colors_24[15]
    if yellow[0] > yellow[2] and yellow[1] > yellow[2]:
        score += 4.0

    # --- White/black absolute levels (15 pts) ---
    white = colors_24[18]  # Should be bright
    black = colors_24[23]  # Should be dark
    white_lum = white.mean()
    black_lum = black.mean()

    # White patch brightness (0-8 pts): want > 0.7
    if white_lum > 0.7:
        score += 8.0
    elif white_lum > 0.5:
        score += 8.0 * (white_lum - 0.5) / 0.2

    # Black patch darkness (0-7 pts): want < 0.15
    if black_lum < 0.15:
        score += 7.0
    elif black_lum < 0.35:
        score += 7.0 * (0.35 - black_lum) / 0.2

    # --- Skin tone warmth (10 pts) ---
    dark_skin = colors_24[0]
    light_skin = colors_24[1]
    # Both skin patches should have R > B (warm tones)
    if dark_skin[0] > dark_skin[2]:
        score += 5.0
    if light_skin[0] > light_skin[2]:
        score += 5.0

    return score


def resolve_chart_orientation(
    image_rgb: np.ndarray,
    box: np.ndarray,
) -> Tuple[np.ndarray, int, float, List[float]]:
    """
    Test all 4 cyclic rotations of the box corners and pick the best orientation.

    Args:
        image_rgb: Full image in RGB format (uint8)
        box: (4, 2) array of detected chart corners

    Returns:
        (best_box, best_rotation, confidence, all_scores)
        - best_box: Corners in the orientation that best matches Macbeth
        - best_rotation: 0-3, which cyclic rotation was chosen
        - confidence: Ratio of best score to second-best (>1.5 = confident)
        - all_scores: List of 4 scores for debugging
    """
    scores = []
    boxes = []

    for rot in range(4):
        rotated_box = _rotate_box_corners(box, rot)
        colors = extract_patch_colors(image_rgb, rotated_box)
        s = orientation_match_score(colors)
        scores.append(s)
        boxes.append(rotated_box)

    # Find best and second-best
    sorted_indices = np.argsort(scores)[::-1]
    best_idx = sorted_indices[0]
    second_idx = sorted_indices[1]

    best_score = scores[best_idx]
    second_score = scores[second_idx]

    # Confidence: how much better is best vs second-best
    confidence = best_score / max(second_score, 0.01)

    return boxes[best_idx], best_idx, confidence, scores


# =============================================================================
# 2. Improved Frame Scoring
# =============================================================================

def compute_sharpness(image_rgb: np.ndarray, box: np.ndarray) -> float:
    """
    Compute sharpness of the chart region using Laplacian variance.

    Higher value = sharper image (less motion blur, better focus).

    Args:
        image_rgb: Full image in RGB (uint8)
        box: (4, 2) chart corner coordinates

    Returns:
        Laplacian variance (float), higher = sharper
    """
    # Warp chart region to canonical size
    canonical_w = MACBETH_COLS * PATCH_SIZE
    canonical_h = MACBETH_ROWS * PATCH_SIZE
    src_pts = np.array(box, dtype=np.float32)
    dst_pts = np.array([
        [0, 0], [canonical_w - 1, 0],
        [canonical_w - 1, canonical_h - 1], [0, canonical_h - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image_rgb, M, (canonical_w, canonical_h))

    # Convert to grayscale and compute Laplacian variance
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.var(laplacian))


def compute_rectangularity(box: np.ndarray) -> float:
    """
    Measure how close the detected quad is to a rectangle.

    Perfect rectangle: all 4 interior angles are 90°.
    Returns score in [0, 1] where 1 = perfect rectangle.

    Args:
        box: (4, 2) array of corner coordinates

    Returns:
        Rectangularity score [0, 1]
    """
    pts = np.array(box, dtype=np.float64)

    angles = []
    for i in range(4):
        p0 = pts[(i - 1) % 4]
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]

        v1 = p0 - p1
        v2 = p2 - p1

        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1, 1)
        angle_deg = np.degrees(np.arccos(cos_angle))
        angles.append(angle_deg)

    # Mean absolute deviation from 90°
    deviations = [abs(a - 90.0) for a in angles]
    mean_dev = np.mean(deviations)

    # Map: 0° deviation → 1.0, 30° deviation → 0.0
    return max(0.0, 1.0 - mean_dev / 30.0)


def compute_frame_quality_v3(
    image_rgb: np.ndarray,
    box: np.ndarray,
    colors_24: np.ndarray,
) -> float:
    """
    Compute composite frame quality score using multiple metrics.

    Returns -1 for invalid detections, otherwise score in [0, 1].

    Weights:
      Sharpness:       0.20
      Rectangularity:  0.20
      Reference match: 0.20
      Exposure:        0.15
      Dynamic range:   0.10
      Gray neutrality: 0.10
      Chart area:      0.05

    Args:
        image_rgb: Full image (uint8)
        box: (4, 2) chart corners (already orientation-corrected)
        colors_24: (24, 3) extracted patch colors [0, 1]

    Returns:
        Quality score in [0, 1], or -1 if invalid
    """
    # --- Chart area (quick rejection + scoring) ---
    pts = np.array(box, dtype=np.float64)
    n = len(pts)
    area = 0.5 * abs(sum(
        pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
        for i in range(n)
    ))
    if area < 10000:
        return -1.0
    area_score = min(area / 80000, 1.0)

    # --- Gray ramp basic validity check ---
    white_lum = colors_24[18].mean()
    black_lum = colors_24[23].mean()
    mid_lum = colors_24[20].mean()

    if white_lum < 0.45 or black_lum > 0.45 or (white_lum - black_lum) < 0.25:
        return -1.0
    if not (black_lum < mid_lum < white_lum):
        return -1.0

    # --- Color diversity check ---
    color_std = np.std(colors_24, axis=0).mean()
    if color_std < 0.04:
        return -1.0

    # --- Sharpness (0.20) ---
    sharpness_raw = compute_sharpness(image_rgb, box)
    # Typical good sharpness: 500-3000+, poor: <200
    sharpness_score = min(sharpness_raw / 2000.0, 1.0)

    # --- Rectangularity (0.20) ---
    rect_score = compute_rectangularity(box)

    # --- Reference match via Delta E (0.20) ---
    mean_de, _, _ = compute_delta_e_error(colors_24, MACBETH_SRGB_D65)
    # Lower dE = better. Map: dE=5 → 1.0, dE=20 → 0.0
    ref_score = max(0.0, 1.0 - (mean_de - 5.0) / 15.0)

    # --- Exposure quality (0.15) ---
    # Check for clipping and good white/black levels
    clipped_bright = np.sum(colors_24 > 0.98) / colors_24.size
    clipped_dark = np.sum(colors_24 < 0.02) / colors_24.size
    clip_penalty = min(clipped_bright + clipped_dark, 0.5) * 2  # 0→0, 0.5→1
    # White should be bright, black should be dark
    white_ok = min(white_lum / 0.85, 1.0)
    black_ok = min((0.3 - min(black_lum, 0.3)) / 0.3, 1.0)
    exposure_score = (white_ok + black_ok) / 2.0 * (1.0 - clip_penalty)

    # --- Dynamic range (0.10) ---
    dynamic_range = white_lum - black_lum
    range_score = min(dynamic_range / 0.65, 1.0)

    # --- Gray neutrality (0.10) ---
    gray_colors = colors_24[GRAY_PATCH_INDICES]
    gray_spreads = np.array([np.std(g) for g in gray_colors])
    avg_spread = np.mean(gray_spreads)
    if avg_spread > 0.15:
        return -1.0
    neutral_score = max(0.0, 1.0 - avg_spread / 0.08)

    # --- Composite score ---
    total = (
        0.20 * sharpness_score +
        0.20 * rect_score +
        0.20 * ref_score +
        0.15 * exposure_score +
        0.10 * range_score +
        0.10 * neutral_score +
        0.05 * area_score
    )

    return total


# =============================================================================
# 3. Coarse+Fine Frame Scanning with Orientation Fix
# =============================================================================

def _detect_single_frame(
    raw_path: str,
    fix_orientation: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, float, List[float]]]:
    """
    Detect Macbeth chart in a single frame and resolve orientation.

    Returns:
        None if no chart detected, otherwise:
        (colors_24, box, best_rotation, orientation_confidence, rotation_scores)
    """
    try:
        image_rgb = read_color_image(raw_path)
        image_rgb = cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        detector = cv2.mcc.CCheckerDetector_create()
        if not detector.process(image_bgr, cv2.mcc.MCC24, 1):
            return None

        checkers = detector.getListColorChecker()
        raw_box = checkers[0].getBox()

        if fix_orientation:
            best_box, best_rot, confidence, rot_scores = resolve_chart_orientation(
                image_rgb, raw_box
            )
        else:
            best_box = np.array(raw_box, dtype=np.float32)
            best_rot = 0
            confidence = 1.0
            rot_scores = [0.0, 0.0, 0.0, 0.0]

        colors = extract_patch_colors(image_rgb, best_box)
        return colors, best_box, best_rot, confidence, rot_scores

    except Exception:
        return None


def detect_chart_frames_v3(
    input_dirs: List[str],
    cam_series_map: Dict[str, str],
    cam_id: str,
    max_detections: int = 15,
    coarse_step: int = 10,
    fine_radius: int = 5,
    top_coarse: int = 5,
    show_progress: bool = True,
) -> Tuple[List[dict], int]:
    """
    Coarse+fine frame scanning across multiple input directories.

    Phase 1 (coarse): Scan every `coarse_step`-th frame, detect chart, score.
    Phase 2 (fine):   Dense scan ±`fine_radius` frames around top `top_coarse` hits.

    Returns:
        (candidates, total_scanned)
        - candidates: List of dicts with keys:
            frame_id, input_dir, cam_series, colors, box, rotation,
            orientation_confidence, rotation_scores, quality_score
          Sorted by quality_score descending, limited to max_detections.
        - total_scanned: Total frames attempted
    """
    all_coarse_hits = []  # (quality, frame_id, input_dir, cam_series, ...)
    total_scanned = 0

    for input_dir in input_dirs:
        cam_series = cam_series_map.get(input_dir)
        if cam_series is None:
            continue

        # Find all frames for this camera in this directory
        pattern = re.compile(rf'^{re.escape(cam_series)}-COLOR\.(\d+)\.raw$')
        frame_ids = []
        for filename in os.listdir(input_dir):
            match = pattern.match(filename)
            if match:
                frame_ids.append(int(match.group(1)))
        frame_ids = sorted(frame_ids)

        if not frame_ids:
            continue

        # --- Phase 1: Coarse scan ---
        coarse_ids = frame_ids[::coarse_step]
        desc = f"  Coarse {cam_id} ({os.path.basename(input_dir)})"
        iterator = tqdm(coarse_ids, desc=desc, leave=False) if show_progress else coarse_ids

        for frame_id in iterator:
            raw_path = os.path.join(
                input_dir,
                f'{cam_series}-COLOR.{str(frame_id).zfill(7)}.raw'
            )
            if not os.path.exists(raw_path):
                continue

            total_scanned += 1
            result = _detect_single_frame(raw_path, fix_orientation=True)
            if result is None:
                continue

            colors, box, rotation, confidence, rot_scores = result

            # Load image for quality scoring
            image_rgb = read_color_image(raw_path)
            image_rgb = cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE)
            quality = compute_frame_quality_v3(image_rgb, box, colors)

            if quality >= 0:
                all_coarse_hits.append({
                    'frame_id': frame_id,
                    'input_dir': input_dir,
                    'cam_series': cam_series,
                    'colors': colors,
                    'box': box,
                    'rotation': rotation,
                    'orientation_confidence': confidence,
                    'rotation_scores': rot_scores,
                    'quality_score': quality,
                })

    # --- Phase 2: Fine scan around top coarse hits ---
    # Sort coarse hits by quality
    all_coarse_hits.sort(key=lambda x: x['quality_score'], reverse=True)
    top_hits = all_coarse_hits[:top_coarse]

    fine_candidates = list(all_coarse_hits)  # Start with all coarse hits
    scanned_frames = set()  # Track (input_dir, frame_id) to avoid duplicates
    for hit in all_coarse_hits:
        scanned_frames.add((hit['input_dir'], hit['frame_id']))

    for hit in top_hits:
        input_dir = hit['input_dir']
        cam_series = hit['cam_series']
        center_frame = hit['frame_id']

        # Find all frame IDs for this directory (recompute, or cache)
        pattern = re.compile(rf'^{re.escape(cam_series)}-COLOR\.(\d+)\.raw$')
        all_frame_ids = sorted(
            int(m.group(1))
            for f in os.listdir(input_dir)
            if (m := pattern.match(f))
        )

        # Get frames within ±fine_radius of center
        center_idx = None
        for idx, fid in enumerate(all_frame_ids):
            if fid == center_frame:
                center_idx = idx
                break
        if center_idx is None:
            continue

        start_idx = max(0, center_idx - fine_radius)
        end_idx = min(len(all_frame_ids), center_idx + fine_radius + 1)
        fine_frame_ids = all_frame_ids[start_idx:end_idx]

        for frame_id in fine_frame_ids:
            if (input_dir, frame_id) in scanned_frames:
                continue
            scanned_frames.add((input_dir, frame_id))

            raw_path = os.path.join(
                input_dir,
                f'{cam_series}-COLOR.{str(frame_id).zfill(7)}.raw'
            )
            if not os.path.exists(raw_path):
                continue

            total_scanned += 1
            result = _detect_single_frame(raw_path, fix_orientation=True)
            if result is None:
                continue

            colors, box, rotation, confidence, rot_scores = result

            image_rgb = read_color_image(raw_path)
            image_rgb = cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE)
            quality = compute_frame_quality_v3(image_rgb, box, colors)

            if quality >= 0:
                fine_candidates.append({
                    'frame_id': frame_id,
                    'input_dir': input_dir,
                    'cam_series': cam_series,
                    'colors': colors,
                    'box': box,
                    'rotation': rotation,
                    'orientation_confidence': confidence,
                    'rotation_scores': rot_scores,
                    'quality_score': quality,
                })

    # Sort by quality and return top N
    fine_candidates.sort(key=lambda x: x['quality_score'], reverse=True)

    # Deduplicate by (input_dir, frame_id) keeping highest quality
    seen = set()
    unique = []
    for c in fine_candidates:
        key = (c['input_dir'], c['frame_id'])
        if key not in seen:
            seen.add(key)
            unique.append(c)

    return unique[:max_detections], total_scanned


# =============================================================================
# 4. Multi-Take Camera Discovery
# =============================================================================

def discover_cameras_multi(input_dirs: List[str]) -> Dict[str, Dict[str, str]]:
    """
    Discover cameras across multiple input directories.

    Returns:
        {cam_id: {input_dir: cam_series, ...}, ...}
        Each camera may appear in multiple directories.
    """
    pattern = re.compile(r'^(\d+)-COLOR\.(\d+)\.raw$')
    cameras = defaultdict(dict)  # cam_id -> {input_dir -> series_id}

    for input_dir in input_dirs:
        if not os.path.isdir(input_dir):
            print(f"  WARNING: Input directory not found: {input_dir}")
            continue
        for filename in os.listdir(input_dir):
            match = pattern.match(filename)
            if match:
                series_id = match.group(1)
                cam_id = series_id[-4:]
                if input_dir not in cameras[cam_id]:
                    cameras[cam_id][input_dir] = series_id

    return dict(cameras)


# =============================================================================
# 5. Visualization & Diagnostics
# =============================================================================

def create_debug_orientation_image(
    raw_path: str,
    cam_id: str,
    output_path: str,
):
    """
    Create orientation debug image showing all 4 rotations and their scores.

    Saved to test_output_dir/debug/{cam_id}_orientation.png
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    try:
        image_rgb = read_color_image(raw_path)
        image_rgb = cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE)
    except Exception as e:
        print(f"    WARNING: Could not load image for orientation debug: {e}")
        return

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    detector = cv2.mcc.CCheckerDetector_create()
    if not detector.process(image_bgr, cv2.mcc.MCC24, 1):
        print(f"    WARNING: No chart detected for orientation debug of {cam_id}")
        return

    raw_box = detector.getListColorChecker()[0].getBox()

    fig, axes = plt.subplots(2, 4, figsize=(24, 12))

    # Top row: warped chart for each rotation
    # Bottom row: patch color grids for each rotation
    canonical_w = MACBETH_COLS * PATCH_SIZE
    canonical_h = MACBETH_ROWS * PATCH_SIZE
    dst_pts = np.array([
        [0, 0], [canonical_w - 1, 0],
        [canonical_w - 1, canonical_h - 1], [0, canonical_h - 1]
    ], dtype=np.float32)

    scores = []
    for rot in range(4):
        rotated_box = _rotate_box_corners(raw_box, rot)
        colors = extract_patch_colors(image_rgb, rotated_box)
        s = orientation_match_score(colors)
        scores.append(s)

        # Warp image
        src_pts = np.array(rotated_box, dtype=np.float32)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(image_rgb, M, (canonical_w, canonical_h))

        axes[0, rot].imshow(warped)
        axes[0, rot].set_title(f'Rotation {rot}\nScore: {s:.1f}', fontsize=11,
                               fontweight='bold' if s == max(scores) else 'normal')
        axes[0, rot].axis('off')

        # Patch color grid
        patch_size = 30
        grid = np.ones((MACBETH_ROWS * patch_size, MACBETH_COLS * patch_size, 3), dtype=np.float32)
        for j in range(24):
            r = j // MACBETH_COLS
            c = j % MACBETH_COLS
            y1, y2 = r * patch_size, (r + 1) * patch_size
            x1, x2 = c * patch_size, (c + 1) * patch_size
            grid[y1:y2, x1:x2] = colors[j]

        axes[1, rot].imshow(np.clip(grid, 0, 1))
        axes[1, rot].set_title(f'Extracted Patches', fontsize=9)
        axes[1, rot].axis('off')

    best_rot = int(np.argmax(scores))
    fig.suptitle(
        f'Camera {cam_id} — Orientation Debug\n'
        f'Best: rotation {best_rot} (score {scores[best_rot]:.1f}), '
        f'Confidence: {scores[best_rot] / max(sorted(scores)[-2], 0.01):.2f}x',
        fontsize=14, fontweight='bold'
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_visualization_v3(
    candidates: List[dict],
    measured_colors: np.ndarray,
    reference_colors: np.ndarray,
    corrected_colors: np.ndarray,
    cam_id: str,
    output_path: str,
    curves=None,
    matrix: np.ndarray = None,
):
    """
    Create per-camera visualization:
      Row 0: Top 3 before/after frames
      Row 1: Tonal curves + chart overlay
      Row 2: Patch comparison grid (Measured / Reference / Corrected)
      Row 3: Per-patch Delta E bar chart + statistics
      Row 4: RGB channel scatter plots
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    num_frames = min(len(candidates), 3)

    fig = plt.figure(figsize=(30, 36))
    gs = GridSpec(5, 6, figure=fig, hspace=0.45, wspace=0.4,
                  top=0.94, bottom=0.03, left=0.05, right=0.95)

    # --- Row 0: Before / After frames ---
    for i in range(num_frames):
        cand = candidates[i]
        raw_path = os.path.join(
            cand['input_dir'],
            f"{cand['cam_series']}-COLOR.{str(cand['frame_id']).zfill(7)}.raw"
        )
        try:
            image_rgb = read_color_image(raw_path)
            image_rgb = cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE)

            # Before
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(image_rgb)
            ax.set_title(
                f'Frame {cand["frame_id"]} (Q={cand["quality_score"]:.2f})\nBEFORE',
                fontsize=9
            )
            ax.axis('off')

            # After
            if curves is not None and matrix is not None:
                image_corrected = apply_hybrid_to_image(image_rgb, curves, matrix)
            else:
                image_corrected = image_rgb
            ax = fig.add_subplot(gs[0, i + 3])
            ax.imshow(image_corrected)
            ax.set_title('AFTER (Hybrid)', fontsize=9)
            ax.axis('off')
        except Exception:
            continue

    # --- Row 1: Tonal curves ---
    if curves is not None:
        channel_names = ['Red', 'Green', 'Blue']
        channel_colors = ['red', 'green', 'blue']
        measured_grays = measured_colors[GRAY_PATCH_INDICES]
        reference_grays = reference_colors[GRAY_PATCH_INDICES]

        for ch in range(3):
            ax = fig.add_subplot(gs[1, ch])
            x_fine = np.linspace(0, 1, 256)
            y_fine = np.clip(curves[ch](x_fine), 0, 1)
            ax.plot(x_fine, y_fine, color=channel_colors[ch], linewidth=2, label='Tonal curve')
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Identity')
            ax.scatter(measured_grays[:, ch], reference_grays[:, ch],
                       color=channel_colors[ch], s=80, zorder=5, edgecolors='black', linewidths=1)
            ax.set_xlabel('Camera value', fontsize=8)
            ax.set_ylabel('Reference value', fontsize=8)
            ax.set_title(f'{channel_names[ch]} Tonal Curve', fontsize=10)
            ax.legend(fontsize=7)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

    # Row 1 (cols 3-5): Orientation info
    ax_info = fig.add_subplot(gs[1, 3:6])
    ax_info.axis('off')
    if candidates:
        cand = candidates[0]
        rot_scores = cand.get('rotation_scores', [0, 0, 0, 0])
        info_text = (
            f"Orientation Debug\n"
            f"─────────────────\n"
            f"Best rotation: {cand.get('rotation', '?')}\n"
            f"Confidence: {cand.get('orientation_confidence', 0):.2f}x\n\n"
            f"Rotation scores:\n"
            f"  Rot 0: {rot_scores[0]:.1f}\n"
            f"  Rot 1: {rot_scores[1]:.1f}\n"
            f"  Rot 2: {rot_scores[2]:.1f}\n"
            f"  Rot 3: {rot_scores[3]:.1f}\n\n"
            f"Frames used: {len(candidates)}\n"
            f"Takes: {len(set(c['input_dir'] for c in candidates))}"
        )
        ax_info.text(0.5, 0.5, info_text, transform=ax_info.transAxes,
                     fontsize=10, va='center', ha='center', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # --- Row 2: Patch comparison grid ---
    ax_patches = fig.add_subplot(gs[2, :])
    patch_size = 35
    labels = ['Measured', 'Reference', 'Corrected']
    colors_list = [measured_colors, reference_colors, corrected_colors]
    grid_h = 3 * (MACBETH_ROWS * patch_size + 8)
    grid_w = MACBETH_COLS * patch_size
    grid_img = np.ones((grid_h, grid_w, 3), dtype=np.float32)

    for row_offset, (label, colors) in enumerate(zip(labels, colors_list)):
        for j in range(24):
            row = j // MACBETH_COLS
            col = j % MACBETH_COLS
            y1 = row_offset * (MACBETH_ROWS * patch_size + 8) + row * patch_size
            y2 = y1 + patch_size
            x1 = col * patch_size
            x2 = x1 + patch_size
            if y2 <= grid_img.shape[0] and x2 <= grid_img.shape[1]:
                grid_img[y1:y2, x1:x2] = colors[j]

    ax_patches.imshow(np.clip(grid_img, 0, 1))
    ax_patches.set_title('Patch Comparison (Measured / Reference / Corrected)', fontsize=11)
    ax_patches.axis('off')

    # --- Row 3: Delta E bar chart + stats ---
    ax_error = fig.add_subplot(gs[3, 0:4])
    before_lab = rgb_to_lab(measured_colors)
    ref_lab = rgb_to_lab(reference_colors)
    after_lab = rgb_to_lab(corrected_colors)

    before_de = delta_e_2000(before_lab, ref_lab)
    after_de = delta_e_2000(after_lab, ref_lab)

    x = np.arange(24)
    width = 0.35
    ax_error.bar(x - width / 2, before_de, width, label='Before', color='red', alpha=0.7)
    ax_error.bar(x + width / 2, after_de, width, label='After', color='green', alpha=0.7)
    ax_error.set_xlabel('Patch Index', fontsize=9)
    ax_error.set_ylabel('Delta E 2000', fontsize=9)
    ax_error.set_title('Per-Patch Color Error', fontsize=10)
    ax_error.legend(fontsize=8)
    ax_error.set_xticks(x)
    ax_error.axhline(y=2.0, color='gray', linestyle='--', alpha=0.5, label='JND threshold')
    ax_error.grid(True, alpha=0.2, axis='y')

    # Stats
    ax_stats = fig.add_subplot(gs[3, 4:6])
    ax_stats.axis('off')
    mean_before = float(np.mean(before_de))
    mean_after = float(np.mean(after_de))
    improvement = (mean_before - mean_after) / mean_before * 100 if mean_before > 0 else 0

    stats_text = (
        f"SUMMARY\n\n"
        f"Mean dE Before: {mean_before:.2f}\n"
        f"Mean dE After:  {mean_after:.2f}\n"
        f"Improvement:    {improvement:.1f}%\n\n"
        f"Max dE Before:  {float(np.max(before_de)):.2f}\n"
        f"Max dE After:   {float(np.max(after_de)):.2f}\n\n"
        f"Frames Used: {len(candidates)}"
    )
    ax_stats.text(0.5, 0.5, stats_text, transform=ax_stats.transAxes,
                  fontsize=10, va='center', ha='center', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # --- Row 4: Channel scatter plots ---
    channels = ['Red', 'Green', 'Blue']
    ch_colors = ['red', 'green', 'blue']
    for ch_idx in range(3):
        ax = fig.add_subplot(gs[4, ch_idx * 2: ch_idx * 2 + 2])
        ax.scatter(reference_colors[:, ch_idx], measured_colors[:, ch_idx],
                   c='gray', alpha=0.5, label='Before', marker='x', s=60)
        ax.scatter(reference_colors[:, ch_idx], corrected_colors[:, ch_idx],
                   c=ch_colors[ch_idx], alpha=0.7, label='After', marker='o', s=60)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax.set_xlabel(f'Reference {channels[ch_idx]}', fontsize=9)
        ax.set_ylabel(f'Camera {channels[ch_idx]}', fontsize=9)
        ax.set_title(f'{channels[ch_idx]} Channel', fontsize=10)
        ax.legend(fontsize=7)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        f'Camera {cam_id} — V3 Hybrid Tonal + Root-Polynomial CCM',
        fontsize=14, fontweight='bold', y=0.97
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches='tight', pad_inches=0.4)
    plt.close()


def create_summary_overview(
    all_results: Dict[str, dict],
    output_path: str,
):
    """
    Create cross-camera overview chart:
      - Mean Delta E per camera (before/after) bar chart
      - Cross-camera consistency metric
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cam_ids = sorted(all_results.keys())
    if not cam_ids:
        return

    before_des = []
    after_des = []
    labels = []

    for cam_id in cam_ids:
        r = all_results[cam_id]
        before_des.append(r.get('before_delta_e_mean', 0))
        after_des.append(r.get('after_delta_e_mean', 0))
        labels.append(cam_id)

    fig, axes = plt.subplots(2, 1, figsize=(max(16, len(cam_ids) * 0.6), 12))

    # --- Top: Per-camera Delta E ---
    x = np.arange(len(labels))
    width = 0.35
    axes[0].bar(x - width / 2, before_des, width, label='Before', color='red', alpha=0.7)
    axes[0].bar(x + width / 2, after_des, width, label='After', color='green', alpha=0.7)
    axes[0].set_xlabel('Camera ID', fontsize=10)
    axes[0].set_ylabel('Mean Delta E 2000', fontsize=10)
    axes[0].set_title('Per-Camera Color Error (Before / After Calibration)', fontsize=12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    axes[0].legend(fontsize=9)
    axes[0].axhline(y=2.0, color='gray', linestyle='--', alpha=0.5)
    axes[0].axhline(y=5.0, color='orange', linestyle='--', alpha=0.3)
    axes[0].grid(True, alpha=0.2, axis='y')

    # --- Bottom: Consistency metrics ---
    if after_des:
        mean_after = np.mean(after_des)
        std_after = np.std(after_des)
        max_after = np.max(after_des)
        min_after = np.min(after_des)

        axes[1].barh(labels, after_des, color='green', alpha=0.6)
        axes[1].axvline(x=mean_after, color='blue', linestyle='-', linewidth=2,
                        label=f'Mean: {mean_after:.2f}')
        axes[1].axvline(x=mean_after + std_after, color='blue', linestyle='--', alpha=0.5,
                        label=f'Std: {std_after:.2f}')
        axes[1].axvline(x=mean_after - std_after, color='blue', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('Delta E 2000 After Calibration', fontsize=10)
        axes[1].set_ylabel('Camera ID', fontsize=10)
        axes[1].set_title(
            f'Cross-Camera Consistency — Mean: {mean_after:.2f}, '
            f'Std: {std_after:.2f}, Range: [{min_after:.2f}, {max_after:.2f}]',
            fontsize=11
        )
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.2, axis='x')
        axes[1].tick_params(axis='y', labelsize=7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_statistics(
    all_results: Dict[str, dict],
    output_path: str,
):
    """
    Generate statistics YAML with per-camera and cross-camera metrics.
    """
    cam_ids = sorted(all_results.keys())

    # Per-camera stats
    per_camera = {}
    after_des = []
    flagged = []

    for cam_id in cam_ids:
        r = all_results[cam_id]
        entry = {
            'method': r.get('method', 'unknown'),
            'frames_used': r.get('n_frames', 0),
            'orientation_rotation': int(r.get('orientation_rotation', 0)),
            'orientation_confidence': round(float(r.get('orientation_confidence', 0)), 3),
            'delta_e_before': round(float(r.get('before_delta_e_mean', 0)), 3),
            'delta_e_after': round(float(r.get('after_delta_e_mean', 0)), 3),
            'delta_e_max_after': round(float(r.get('after_delta_e_max', 0)), 3),
            'improvement_pct': round(float(r.get('improvement', 0)), 1),
        }
        per_camera[cam_id] = entry

        after_de = r.get('after_delta_e_mean', 0)
        after_des.append(after_de)

        # Flag cameras with issues
        if r.get('orientation_confidence', 99) < 1.3:
            flagged.append({'camera': cam_id, 'reason': 'low orientation confidence'})
        if after_de > 8:
            flagged.append({'camera': cam_id, 'reason': f'high residual dE ({after_de:.1f})'})

    # Cross-camera stats
    cross_camera = {}
    if after_des:
        cross_camera = {
            'mean_delta_e_after': round(float(np.mean(after_des)), 3),
            'std_delta_e_after': round(float(np.std(after_des)), 3),
            'max_delta_e_after': round(float(np.max(after_des)), 3),
            'min_delta_e_after': round(float(np.min(after_des)), 3),
            'n_cameras': len(after_des),
        }

    stats = {
        'cross_camera': cross_camera,
        'flagged_cameras': flagged,
        'per_camera': per_camera,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.safe_dump(stats, f, sort_keys=False, default_flow_style=False)


# =============================================================================
# 6. Single Camera Processing Pipeline
# =============================================================================

def process_single_camera(
    cam_id: str,
    input_dirs: List[str],
    cam_series_map: Dict[str, str],
    reference_colors: np.ndarray,
    max_detections: int = 15,
    lut_size: int = 64,
    ridge_alpha: Optional[float] = None,
    weight_skin: float = 2.0,
    weight_grays: float = 1.5,
    show_progress: bool = True,
) -> Tuple[Optional[np.ndarray], dict, List[dict]]:
    """
    Full processing pipeline for one camera.

    Returns:
        (lut, result_dict, candidates)
        - lut: (lut_size, lut_size, lut_size, 3) LUT array, or None on failure
        - result_dict: Metrics and metadata
        - candidates: List of frame candidate dicts (for visualization)
    """
    # Detect and score frames across all takes
    candidates, total_scanned = detect_chart_frames_v3(
        input_dirs=input_dirs,
        cam_series_map=cam_series_map,
        cam_id=cam_id,
        max_detections=max_detections,
        show_progress=show_progress,
    )

    if not candidates:
        return None, {
            'error': f'No chart detected in {total_scanned} frames',
            'total_scanned': total_scanned,
        }, []

    print(f"  -> Scanned {total_scanned} frames, {len(candidates)} valid detections")

    # Extract colors with RANSAC
    all_colors = [c['colors'] for c in candidates]
    measured_colors = ransac_filter_patches_per_patch(all_colors)

    # Orientation info (from best frame)
    best_cand = candidates[0]
    orientation_rotation = best_cand.get('rotation', 0)
    orientation_confidence = best_cand.get('orientation_confidence', 0)

    # Compute before Delta E
    before_de_mean, before_de_max, _ = compute_delta_e_error(
        measured_colors, reference_colors
    )

    # Validate gray patches for tonal curve fitting
    if not validate_tonal_curves(measured_colors):
        print(f"  -> WARNING: Gray patches not monotonic, attempting correction anyway")

    # Hybrid tonal + polynomial CCM
    try:
        curves, poly_matrix, hybrid_metrics = hybrid_correction_pipeline(
            measured_colors, reference_colors,
            ridge_alpha=ridge_alpha,
            weight_skin=weight_skin,
            weight_grays=weight_grays,
        )

        lut = create_hybrid_lut(curves, poly_matrix, lut_size)

        # Compute corrected colors for metrics
        normalized = apply_tonal_curves(measured_colors, curves)
        phi = build_root_poly_basis(normalized)
        corrected_colors = np.clip(phi @ poly_matrix, 0, 1).astype(np.float32)

        after_de_mean, after_de_max, _ = compute_delta_e_error(
            corrected_colors, reference_colors
        )
        improvement = (before_de_mean - after_de_mean) / before_de_mean * 100 if before_de_mean > 0 else 0

        result = {
            'method': 'hybrid_tonal_poly',
            'n_frames': len(candidates),
            'total_scanned': total_scanned,
            'orientation_rotation': orientation_rotation,
            'orientation_confidence': float(orientation_confidence),
            'before_delta_e_mean': float(before_de_mean),
            'before_delta_e_max': float(before_de_max),
            'tonal_only_delta_e_mean': hybrid_metrics['tonal_delta_e_mean'],
            'after_delta_e_mean': float(after_de_mean),
            'after_delta_e_max': float(after_de_max),
            'improvement': float(improvement),
            'ridge_alpha': hybrid_metrics['ridge_alpha'],
            'loo_cv_delta_e': hybrid_metrics['loo_cv_delta_e'],
            'measured_colors': measured_colors,
            'corrected_colors': corrected_colors,
            'curves': curves,
            'poly_matrix': poly_matrix,
        }

        print(
            f"  -> dE Before: {before_de_mean:.2f}  "
            f"Tonal: {hybrid_metrics['tonal_delta_e_mean']:.2f}  "
            f"Hybrid: {after_de_mean:.2f}  "
            f"(alpha={hybrid_metrics['ridge_alpha']:.1e}, "
            f"rot={orientation_rotation}, conf={orientation_confidence:.2f})"
        )

        return lut, result, candidates

    except Exception as e:
        print(f"  -> ERROR in hybrid pipeline: {e}")
        import traceback
        traceback.print_exc()
        return None, {
            'error': str(e),
            'before_delta_e_mean': float(before_de_mean),
        }, candidates


# =============================================================================
# 7. Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Macbeth ColorChecker Calibration V3 — Orientation-Aware + Multi-Take'
    )
    parser.add_argument(
        '--input_dirs', type=str, nargs='+', required=True,
        help='One or more input directories with Macbeth captures (multiple takes)'
    )
    parser.add_argument(
        '--output_dir', type=str, required=True,
        help='Path to output LUT directory'
    )
    parser.add_argument(
        '--test_output_dir', type=str, default=None,
        help='Path to test output directory for diagnostics (visualizations, stats)'
    )
    parser.add_argument(
        '--lut_size', type=int, default=64,
        help='3D LUT size (default: 64)'
    )
    parser.add_argument(
        '--max_detections', type=int, default=15,
        help='Number of best frames to use per camera (default: 15)'
    )
    parser.add_argument(
        '--coarse_step', type=int, default=10,
        help='Frame step for coarse scanning (default: 10)'
    )
    parser.add_argument(
        '--visualize', action='store_true',
        help='Generate per-camera visualization and cross-camera overview'
    )
    parser.add_argument(
        '--debug_orientation', action='store_true',
        help='Generate orientation debug images for each camera'
    )
    parser.add_argument(
        '--ridge_alpha', type=float, default=None,
        help='Fixed Ridge alpha (default: auto via LOO-CV)'
    )
    parser.add_argument(
        '--weight_skin', type=float, default=2.0,
        help='Extra weight for skin tone patches (default: 2.0)'
    )
    parser.add_argument(
        '--weight_grays', type=float, default=1.5,
        help='Extra weight for gray patches (default: 1.5)'
    )
    args = parser.parse_args()

    # Validate inputs
    valid_dirs = [d for d in args.input_dirs if os.path.isdir(d)]
    if not valid_dirs:
        print("ERROR: No valid input directories found")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # Set up test output directories
    vis_dir = None
    debug_dir = None
    if args.test_output_dir:
        if args.visualize:
            vis_dir = os.path.join(args.test_output_dir, 'visualizations')
            os.makedirs(vis_dir, exist_ok=True)
        if args.debug_orientation:
            debug_dir = os.path.join(args.test_output_dir, 'debug')
            os.makedirs(debug_dir, exist_ok=True)

    # Discover cameras across all takes
    print(f"Scanning {len(valid_dirs)} input directories...")
    for d in valid_dirs:
        print(f"  {d}")

    cameras = discover_cameras_multi(valid_dirs)
    print(f"Found {len(cameras)} cameras: {sorted(cameras.keys())}")

    # Reference: standard Macbeth sRGB D65
    reference_colors = MACBETH_SRGB_D65.copy()
    print(f"\nUsing standard Macbeth ColorChecker sRGB D65 reference")
    print(f"Method: Hybrid tonal + root-polynomial CCM (v2)")
    print(f"Ridge alpha: {'auto (LOO-CV)' if args.ridge_alpha is None else args.ridge_alpha}")
    print(f"Max detections per camera: {args.max_detections}")
    print(f"Coarse scan step: {args.coarse_step}")

    # Process each camera
    print(f"\n{'='*60}")
    print("Processing cameras")
    print(f"{'='*60}")

    all_results = {}
    failed_cameras = []
    sorted_cams = sorted(cameras.keys())

    for i, cam_id in enumerate(sorted_cams):
        print(f"\n[{i + 1}/{len(sorted_cams)}] Camera {cam_id}")
        cam_dirs = cameras[cam_id]

        # Build series map: {input_dir -> cam_series}
        cam_series_map = cam_dirs

        lut, result, candidates = process_single_camera(
            cam_id=cam_id,
            input_dirs=valid_dirs,
            cam_series_map=cam_series_map,
            reference_colors=reference_colors,
            max_detections=args.max_detections,
            lut_size=args.lut_size,
            ridge_alpha=args.ridge_alpha,
            weight_skin=args.weight_skin,
            weight_grays=args.weight_grays,
        )

        if lut is None:
            print(f"  -> FAILED: {result.get('error', 'unknown')}")
            failed_cameras.append(cam_id)
            continue

        # Save LUT
        lut_path = os.path.join(args.output_dir, f"{cam_id}.cube")
        save_cube_lut(lut, lut_path, title=cam_id)

        # Store result (strip non-serializable fields for summary)
        result_clean = {k: v for k, v in result.items()
                        if k not in ('measured_colors', 'corrected_colors', 'curves', 'poly_matrix')}
        all_results[cam_id] = result_clean

        # --- Debug orientation ---
        if args.debug_orientation and debug_dir and candidates:
            best_cand = candidates[0]
            raw_path = os.path.join(
                best_cand['input_dir'],
                f"{best_cand['cam_series']}-COLOR.{str(best_cand['frame_id']).zfill(7)}.raw"
            )
            debug_path = os.path.join(debug_dir, f'{cam_id}_orientation.png')
            create_debug_orientation_image(raw_path, cam_id, debug_path)

        # --- Per-camera visualization ---
        if args.visualize and vis_dir:
            measured_colors = result.get('measured_colors')
            corrected_colors = result.get('corrected_colors')
            curves = result.get('curves')
            poly_matrix = result.get('poly_matrix')

            if measured_colors is not None and corrected_colors is not None:
                vis_path = os.path.join(vis_dir, f'{cam_id}_comparison.png')
                create_visualization_v3(
                    candidates=candidates,
                    measured_colors=measured_colors,
                    reference_colors=reference_colors,
                    corrected_colors=corrected_colors,
                    cam_id=cam_id,
                    output_path=vis_path,
                    curves=curves,
                    matrix=poly_matrix,
                )

    # --- Summary ---
    print(f"\n{'='*60}")
    print("CALIBRATION SUMMARY")
    print(f"{'='*60}")
    print(f"Method: Hybrid tonal + root-polynomial CCM (v3)")
    print(f"Reference: Standard sRGB D65")
    print(f"Total cameras: {len(cameras)}")
    print(f"Successful: {len(all_results)}")
    print(f"Failed: {len(failed_cameras)}")

    if failed_cameras:
        print(f"Failed cameras: {failed_cameras}")

    header = f"{'Camera':<8} {'Method':<20} {'dE Before':<10} {'dE After':<10} {'Improve%':<10} {'Rot':<5} {'Conf':<6} {'Frames'}"
    print(f"\n{header}")
    print("-" * len(header))

    for cam_id in sorted(all_results.keys()):
        r = all_results[cam_id]
        before = r.get('before_delta_e_mean', 0)
        after = r.get('after_delta_e_mean', 0)
        improve = r.get('improvement', 0)
        rot = r.get('orientation_rotation', 0)
        conf = r.get('orientation_confidence', 0)
        n_frames = r.get('n_frames', 0)
        print(
            f"{cam_id:<8} {r['method']:<20} {before:<10.2f} {after:<10.2f} "
            f"{improve:<10.1f} {rot:<5} {conf:<6.2f} {n_frames}"
        )

    # --- Cross-camera overview ---
    if args.test_output_dir and all_results:
        overview_path = os.path.join(args.test_output_dir, 'overview.png')
        create_summary_overview(all_results, overview_path)
        print(f"\nOverview saved to: {overview_path}")

        stats_path = os.path.join(args.test_output_dir, 'statistics.yaml')
        generate_statistics(all_results, stats_path)
        print(f"Statistics saved to: {stats_path}")

    # Save calibration summary YAML
    def _sanitize_for_yaml(obj):
        """Convert numpy types to native Python for YAML serialization."""
        if isinstance(obj, dict):
            return {k: _sanitize_for_yaml(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_sanitize_for_yaml(v) for v in obj]
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    summary_path = os.path.join(args.output_dir, 'calibration_summary_v3.yaml')
    summary = _sanitize_for_yaml({
        'version': 'v3',
        'method': 'hybrid_tonal_poly',
        'reference': 'srgb_d65',
        'orientation_aware': True,
        'multi_take': len(valid_dirs) > 1,
        'n_takes': len(valid_dirs),
        'total_cameras': len(cameras),
        'successful': len(all_results),
        'failed': len(failed_cameras),
        'failed_cameras': failed_cameras,
        'results': all_results,
    })
    with open(summary_path, 'w') as f:
        yaml.safe_dump(summary, f, sort_keys=False, default_flow_style=False)

    print(f"\nLUTs saved to: {args.output_dir}")
    print(f"Summary saved to: {summary_path}")
    if vis_dir:
        print(f"Visualizations saved to: {vis_dir}")
    if debug_dir:
        print(f"Orientation debug saved to: {debug_dir}")


if __name__ == '__main__':
    main()
