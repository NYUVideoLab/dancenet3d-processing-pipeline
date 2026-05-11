#!/usr/bin/env python3

import os
import glob
import re
from pathlib import Path
import argparse
import cv2
import numpy as np
import time
import sys
import json
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
dataset_prep_dir = os.path.join(parent_dir, 'dataset-prep')
sys.path.insert(0, dataset_prep_dir)
from utils.structure_v2 import *
from utils.prepare_data import *
from utils.prepare_data import apply_3d_lut, load_cube_luts_from_dir
from utils.depth_utils import *

sam3_scripts_dir = os.path.join(dataset_prep_dir, 'submodule', 'sam3', 'scripts')
sys.path.insert(0, sam3_scripts_dir)
from sam3_extractor import SAM3MaskExtractor, SAM3VideoMaskExtractor

from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple
from PIL import Image as PILImage

VIDEO_OVERLAY_COLOR = np.array([255, 0, 0], dtype=np.uint8)


def preload_camera_images_as_pil(
    cam_id: str,
    frame_image_paths: List[Path],
) -> Tuple[str, List[PILImage.Image]]:
    images = []
    for path in tqdm(frame_image_paths, desc=f"Loading {cam_id}", leave=False,
                     bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}'):
        img = PILImage.open(path).convert("RGB")
        images.append(img)
    return cam_id, images


def save_video_mode_overlay(
    image_path: Path,
    mask_path: Path,
    output_path: Path,
    prompts: list,
    alpha: float = 0.5,
):
    img = cv2.imread(str(image_path))
    if img is None:
        return

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    overlay = img_rgb.copy()

    mask_bool = mask > 127
    overlay[mask_bool] = (alpha * VIDEO_OVERLAY_COLOR + (1 - alpha) * overlay[mask_bool]).astype(np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)

    legend_y = 25
    cv2.putText(overlay, "VIDEO MODE", (10, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(overlay, "VIDEO MODE", (10, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    legend_y += 22
    cv2.rectangle(overlay, (10, legend_y - 12), (25, legend_y + 2),
                 tuple(VIDEO_OVERLAY_COLOR.tolist()), -1)
    cv2.putText(overlay, "Combined mask", (30, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    cv2.putText(overlay, "Combined mask", (30, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    legend_y += 18
    cv2.putText(overlay, "Prompts:", (10, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    for i, prompt_config in enumerate(prompts):
        prompt_text = prompt_config.get('text_prompt', '')[:30]
        legend_y += 18
        text = f"  {i+1}. {prompt_text}"
        cv2.putText(overlay, text, (10, legend_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), overlay_bgr)


def parse_args():
    parser = argparse.ArgumentParser(description="Process images and masks for a whole sequence")
    parser.add_argument("--root_path", type=str, required=True, help="Root path for the dataset")
    parser.add_argument("--pose_path", type=str, required=True, help="Path to the pose files")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the processed images and masks")
    parser.add_argument("--save_depth", type=bool, default=True, help="Whether to save the depth images")
    parser.add_argument("--lut_dir", type=str, default="../dataset-prep/color_lut", help="Directory of .cube LUT files keyed by camera id or series id")
    parser.add_argument("--lut_input_order", type=str, default="bgr", choices=["rgb","bgr"], help="Channel order of input images to LUT")
    parser.add_argument("--lut_axes", type=str, default="rgb", choices=["rgb","rbg","grb","gbr","brg","bgr"], help="Axis order used by the LUT file")
    parser.add_argument("--lut_row_order", type=str, default="rgb", choices=["rgb","rbg","grb","gbr","brg","bgr"], help="Row order in .cube file (fastest->slowest axis)")
    parser.add_argument("--start_frame", type=int, default=None, help="Start processing from this frame ID (inclusive)")
    parser.add_argument("--end_frame", type=int, default=None, help="Stop processing at this frame ID (inclusive)")
    parser.add_argument("--sam3_prompts", type=str,
        default='[{"text_prompt": "A human in the foreground.", "confidence_threshold": 0.25, "score_ratio": 0.3}]',
        help="JSON list of foreground prompt configs")
    parser.add_argument("--sam3_bg_prompts", type=str, default=None,
        help="JSON list of background prompt configs (optional)")
    parser.add_argument("--sam3_bg_subtract_threshold", type=float, default=0.1,
        help="Apply background subtraction when max_score < this (default: 0.1)")
    parser.add_argument("--sam3_min_fallback_score", type=float, default=0.005,
        help="Minimum absolute score in fallback mode (default: 0.005)")
    parser.add_argument("--sam3_min_component_ratio", type=float, default=1.0,
        help="Keep components >= this ratio of largest (1.0 = only largest, default: 1.0)")
    parser.add_argument("--sam3_morph_close_size", type=int, default=0,
        help="Morphological closing kernel size (0 = disabled, default: 0)")
    parser.add_argument("--video_mode", action="store_true", default=False,
        help="Use SAM3 video mode (process each camera as video sequence for temporal consistency)")
    parser.add_argument("--video_prompt_frame", type=int, default=None,
        help="Actual frame number to apply prompt in video mode")
    parser.add_argument("--skip_image_conversion", action="store_true", default=False,
        help="Skip image/depth extraction phase")
    parser.add_argument("--no_overlays", action="store_true", default=False,
        help="Disable overlay generation")
    parser.add_argument("--no_preload", action="store_true", default=False,
        help="Disable background image preloading in video mode")
    parser.add_argument("--single_camera", type=str, default=None,
        help="Process only this camera ID")
    return parser.parse_args()


def find_frame_ids(root_path):
    pattern = os.path.join(root_path, "*-COLOR.*.raw")
    files = glob.glob(pattern)

    frame_ids = set()
    for file in files:
        filename = os.path.basename(file)
        match = re.search(r'-COLOR\.(\d+)\.raw$', filename)
        if match:
            frame_ids.add(int(match.group(1)))

    return sorted(frame_ids)


def get_camera_list(pose_path: str, single_camera: str = None) -> list:
    camera_list = [c.split('.')[0] for c in os.listdir(pose_path) if c.endswith('.json')]

    if single_camera is not None:
        if single_camera in camera_list:
            return [single_camera]
        else:
            raise ValueError(f"Camera '{single_camera}' not found in pose directory. Available cameras: {camera_list}")

    return camera_list


def extract_frame_images(
    frame_id: int,
    root_path: str,
    pose_path: str,
    base_save_path: str,
    save_depth: bool,
    lut_map: dict,
    lut_input_order: str,
    lut_axes: str,
    single_camera: str = None,
) -> bool:
    padded_frame_id = f"{frame_id:07d}"
    frame_save_path = os.path.join(base_save_path, padded_frame_id)
    os.makedirs(frame_save_path, exist_ok=True)

    camera_list = get_camera_list(pose_path, single_camera)

    image_with_bg_path = os.path.join(frame_save_path, 'images_with_bg')
    image_no_lut_path = os.path.join(frame_save_path, 'images_no_lut')
    image_path = os.path.join(frame_save_path, 'images')
    os.makedirs(image_with_bg_path, exist_ok=True)
    os.makedirs(image_no_lut_path, exist_ok=True)
    os.makedirs(image_path, exist_ok=True)

    if save_depth:
        depth_with_bg_path = os.path.join(frame_save_path, 'depth_with_bg')
        depth_path = os.path.join(frame_save_path, 'depth')
        os.makedirs(depth_with_bg_path, exist_ok=True)
        os.makedirs(depth_path, exist_ok=True)

    try:
        for cam_id in camera_list:
            cam_info = CameraInfo.from_meta(get_meta_path(root_path, cam_id))
            vf = ViewFrame.load_from_path(
                cam_info=cam_info,
                color_path=get_color_raw_path(root_path, padded_frame_id, cam_id, 1),
                load_depth=save_depth
            )

            color_img_undistorted = cv2.undistort(
                vf.color_img, cam_info.color_intrinsics, cam_info.color_distortion
            )
            color_img_undistorted = cv2.cvtColor(color_img_undistorted, cv2.COLOR_RGB2BGR)
            color_img_undistorted = cv2.rotate(color_img_undistorted, cv2.ROTATE_90_CLOCKWISE)

            cv2.imwrite(os.path.join(image_no_lut_path, f'{cam_id}.png'), color_img_undistorted)

            if isinstance(lut_map, dict) and cam_id in lut_map:
                color_img_undistorted = apply_3d_lut(
                    color_img_undistorted, lut_map[cam_id],
                    input_order=lut_input_order, lut_axes=lut_axes
                )

            cv2.imwrite(os.path.join(image_with_bg_path, f'{cam_id}.png'), color_img_undistorted)

            if save_depth:
                color_space_depth = get_depth_in_color_space(vf, cam_info)
                depth_img = cv2.rotate(color_space_depth, cv2.ROTATE_90_CLOCKWISE)
                np.save(os.path.join(depth_with_bg_path, f'{cam_id}.npy'), depth_img)

        return True

    except Exception as e:
        print(f"Error extracting frame {padded_frame_id}: {e}")
        return False


def segment_and_create_rgba(
    frame_id: int,
    pose_path: str,
    base_save_path: str,
    save_depth: bool,
    sam3_extractor,
    prompts: list,
    bg_prompts: list,
    bg_subtract_threshold: float,
    min_fallback_score: float,
    min_component_ratio: float,
    morph_close_size: int,
    save_overlays: bool = False,
    single_camera: str = None,
) -> bool:
    padded_frame_id = f"{frame_id:07d}"
    frame_save_path = os.path.join(base_save_path, padded_frame_id)

    camera_list = get_camera_list(pose_path, single_camera)

    image_with_bg_path = os.path.join(frame_save_path, 'images_with_bg')
    mask_path = os.path.join(frame_save_path, 'masks')
    image_path = os.path.join(frame_save_path, 'images')

    if save_depth:
        depth_with_bg_path = os.path.join(frame_save_path, 'depth_with_bg')
        depth_path = os.path.join(frame_save_path, 'depth')
        os.makedirs(depth_path, exist_ok=True)

    os.makedirs(image_path, exist_ok=True)

    try:
        sam3_extractor.process_frame(
            frame_path=frame_save_path,
            prompts=prompts,
            bg_prompts=bg_prompts,
            bg_subtract_threshold=bg_subtract_threshold,
            min_fallback_score=min_fallback_score,
            min_component_ratio=min_component_ratio,
            morph_close_size=morph_close_size,
            save_overlays=save_overlays,
            single_camera=single_camera,
        )

        for cam_id in camera_list:
            try:
                mask = cv2.imread(os.path.join(mask_path, f'{cam_id}.png'), cv2.IMREAD_UNCHANGED)
                if mask is None:
                    print(f"Warning: Mask file not found for camera {cam_id}, skipping")
                    continue

                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                mask = mask.astype(np.uint8)

                img = cv2.imread(os.path.join(image_with_bg_path, f'{cam_id}.png'), cv2.IMREAD_UNCHANGED)
                if img is None:
                    print(f"Warning: Image file not found for camera {cam_id}, skipping")
                    continue

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                binary_mask = (mask > 127)

                masked_img = img.copy()
                masked_img[~binary_mask] = 0

                rgba = np.dstack((masked_img, mask))
                rgba = cv2.cvtColor(rgba, cv2.COLOR_RGB2BGRA)
                cv2.imwrite(os.path.join(image_path, f'{cam_id}.png'), rgba)

                if save_depth:
                    depth_npy = os.path.join(depth_with_bg_path, f'{cam_id}.npy')
                    if os.path.exists(depth_npy):
                        depth_img = np.load(depth_npy)
                        depth_img_masked = np.where(binary_mask.astype(bool), depth_img, np.nan)
                        np.save(os.path.join(depth_path, f'{cam_id}.npy'), depth_img_masked)

            except Exception as e:
                print(f"Error processing mask for camera {cam_id}: {e}")
                continue

        return True

    except Exception as e:
        print(f"Error segmenting frame {padded_frame_id}: {e}")
        return False


def validate_existing_images(
    frame_ids: list,
    base_save_path: str,
    pose_path: str,
    save_depth: bool,
    single_camera: str = None,
) -> None:
    camera_list = get_camera_list(pose_path, single_camera)

    missing_frames = []
    missing_cameras = []
    missing_depth_frames = []

    for frame_id in frame_ids:
        padded_frame_id = f"{frame_id:07d}"
        frame_save_path = os.path.join(base_save_path, padded_frame_id)
        image_with_bg_path = os.path.join(frame_save_path, 'images_with_bg')

        if not os.path.exists(image_with_bg_path):
            missing_frames.append(padded_frame_id)
            continue

        for cam_id in camera_list:
            img_file = os.path.join(image_with_bg_path, f'{cam_id}.png')
            if not os.path.exists(img_file):
                missing_cameras.append(f"{padded_frame_id}/{cam_id}")

        if save_depth:
            depth_with_bg_path = os.path.join(frame_save_path, 'depth_with_bg')
            if not os.path.exists(depth_with_bg_path):
                missing_depth_frames.append(padded_frame_id)

    if missing_frames:
        sample = missing_frames[:10]
        msg = f"Missing images_with_bg/ directories for {len(missing_frames)} frames: {sample}"
        if len(missing_frames) > 10:
            msg += f"... and {len(missing_frames) - 10} more"
        raise FileNotFoundError(msg)

    if missing_cameras:
        sample = missing_cameras[:10]
        print(f"Warning: {len(missing_cameras)} camera images missing: {sample}")
        if len(missing_cameras) > 10:
            print(f"... and {len(missing_cameras) - 10} more")

    if missing_depth_frames:
        sample = missing_depth_frames[:10]
        print(f"Warning: depth_with_bg/ missing for {len(missing_depth_frames)} frames: {sample}")
        if len(missing_depth_frames) > 10:
            print(f"... and {len(missing_depth_frames) - 10} more")

    print(f"Validation passed: Found images for {len(frame_ids)} frames, {len(camera_list)} cameras")


def process_all_frames_video_mode(
    frame_ids,
    root_path,
    pose_path,
    base_save_path,
    save_depth,
    lut_map,
    lut_input_order,
    lut_axes,
    prompts,
    min_component_ratio,
    video_prompt_frame_idx=0,
    skip_image_conversion=False,
    morph_close_size=0,
    save_overlays=False,
    no_preload=False,
    single_camera=None,
):
    camera_list = get_camera_list(pose_path, single_camera)
    print(f"\n[Video Mode] {len(frame_ids)} frames, {len(camera_list)} cameras")

    errors = []

    if not skip_image_conversion:
        print("\nPhase 1: Extracting images...")

        for frame_id in tqdm(frame_ids, desc="Extracting frames"):
            padded_frame_id = f"{frame_id:07d}"
            frame_save_path = os.path.join(base_save_path, padded_frame_id)
            os.makedirs(frame_save_path, exist_ok=True)

            image_with_bg_path = os.path.join(frame_save_path, 'images_with_bg')
            image_no_lut_path = os.path.join(frame_save_path, 'images_no_lut')
            os.makedirs(image_with_bg_path, exist_ok=True)
            os.makedirs(image_no_lut_path, exist_ok=True)

            if save_depth:
                depth_with_bg_path = os.path.join(frame_save_path, 'depth_with_bg')
                os.makedirs(depth_with_bg_path, exist_ok=True)
                depth_path = os.path.join(frame_save_path, 'depth')
                os.makedirs(depth_path, exist_ok=True)

            image_path = os.path.join(frame_save_path, 'images')
            os.makedirs(image_path, exist_ok=True)

            for cam_id in camera_list:
                try:
                    cam_info = CameraInfo.from_meta(get_meta_path(root_path, cam_id))
                    vf = ViewFrame.load_from_path(
                        cam_info=cam_info,
                        color_path=get_color_raw_path(root_path, padded_frame_id, cam_id, 1),
                        load_depth=save_depth
                    )

                    color_img_undistorted = cv2.undistort(
                        vf.color_img, cam_info.color_intrinsics, cam_info.color_distortion
                    )
                    color_img_undistorted = cv2.cvtColor(color_img_undistorted, cv2.COLOR_RGB2BGR)
                    color_img_undistorted = cv2.rotate(color_img_undistorted, cv2.ROTATE_90_CLOCKWISE)

                    # Save image without LUT applied
                    cv2.imwrite(os.path.join(image_no_lut_path, f'{cam_id}.png'), color_img_undistorted)

                    if isinstance(lut_map, dict) and cam_id in lut_map:
                        color_img_undistorted = apply_3d_lut(
                            color_img_undistorted, lut_map[cam_id],
                            input_order=lut_input_order, lut_axes=lut_axes
                        )

                    cv2.imwrite(os.path.join(image_with_bg_path, f'{cam_id}.png'), color_img_undistorted)

                    if save_depth:
                        color_space_depth = get_depth_in_color_space(vf, cam_info)
                        depth_img = cv2.rotate(color_space_depth, cv2.ROTATE_90_CLOCKWISE)
                        np.save(os.path.join(depth_with_bg_path, f'{cam_id}.npy'), depth_img)

                except Exception as e:
                    errors.append(f"Phase 1 - frame {padded_frame_id} cam {cam_id}: {e}")
    else:
        print("\nPhase 1: Skipped (using existing images)")
        validate_existing_images(frame_ids, base_save_path, pose_path, save_depth, single_camera)

    print("\nPhase 2: Video segmentation...")
    if not no_preload:
        print("(Background preloading enabled - overlapping I/O with GPU)")
    video_extractor = SAM3VideoMaskExtractor()

    camera_paths = {}
    for cam_id in camera_list:
        camera_paths[cam_id] = [
            Path(base_save_path) / f"{frame_id:07d}" / "images_with_bg" / f"{cam_id}.png"
            for frame_id in frame_ids
        ]

    def process_camera_with_preload(cam_id, frame_image_paths, preloaded_images=None):
        try:
            masks_dict = video_extractor.process_camera_sequence(
                camera_id=cam_id,
                frame_image_paths=frame_image_paths,
                prompts=prompts,
                prompt_frame_idx=video_prompt_frame_idx,
                min_component_ratio=min_component_ratio,
                morph_close_size=morph_close_size,
                preloaded_images=preloaded_images,
            )

            for idx, frame_id in enumerate(frame_ids):
                if idx in masks_dict:
                    padded_frame_id = f"{frame_id:07d}"
                    mask_dir = Path(base_save_path) / padded_frame_id / "masks"
                    mask_dir.mkdir(exist_ok=True)
                    cv2.imwrite(str(mask_dir / f"{cam_id}.png"), masks_dict[idx])
            print(f"Camera {cam_id} masks saved successfully")
            return True
        except Exception as e:
            errors.append(f"Phase 2 - camera {cam_id}: {e}")
            for frame_id in frame_ids:
                padded_frame_id = f"{frame_id:07d}"
                mask_dir = Path(base_save_path) / padded_frame_id / "masks"
                mask_dir.mkdir(exist_ok=True)
                mask_path = mask_dir / f"{cam_id}.png"
                if not mask_path.exists():
                    img_path = Path(base_save_path) / padded_frame_id / "images_with_bg" / f"{cam_id}.png"
                    try:
                        img = cv2.imread(str(img_path))
                        h, w = img.shape[:2]
                        empty_mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.imwrite(str(mask_path), empty_mask)
                    except Exception:
                        pass
            return False

    if no_preload:
        for cam_idx, cam_id in enumerate(camera_list):
            print(f"Camera {cam_idx + 1}/{len(camera_list)}: {cam_id}")
            process_camera_with_preload(cam_id, camera_paths[cam_id], preloaded_images=None)
    else:
        with ThreadPoolExecutor(max_workers=1) as executor:
            current_future = executor.submit(
                preload_camera_images_as_pil, camera_list[0], camera_paths[camera_list[0]]
            )

            for cam_idx, cam_id in enumerate(camera_list):
                print(f"Camera {cam_idx + 1}/{len(camera_list)}: {cam_id}")

                _, preloaded_pil_images = current_future.result()

                if cam_idx + 1 < len(camera_list):
                    next_cam = camera_list[cam_idx + 1]
                    current_future = executor.submit(
                        preload_camera_images_as_pil, next_cam, camera_paths[next_cam]
                    )

                process_camera_with_preload(cam_id, camera_paths[cam_id], preloaded_images=preloaded_pil_images)

                del preloaded_pil_images

    video_extractor.cleanup()

    print("\nPhase 3: Creating RGBA images...")

    for frame_id in tqdm(frame_ids, desc="Creating RGBA images"):
        padded_frame_id = f"{frame_id:07d}"
        frame_save_path = Path(base_save_path) / padded_frame_id

        mask_path = frame_save_path / "masks"
        image_with_bg_path = frame_save_path / "images_with_bg"
        image_path = frame_save_path / "images"

        if save_depth:
            depth_with_bg_path = frame_save_path / "depth_with_bg"
            depth_path = frame_save_path / "depth"

        for cam_id in camera_list:
            try:
                mask_file = mask_path / f"{cam_id}.png"
                if not mask_file.exists():
                    continue

                mask = cv2.imread(str(mask_file), cv2.IMREAD_UNCHANGED)
                if mask is None:
                    continue

                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                mask = mask.astype(np.uint8)

                img = cv2.imread(str(image_with_bg_path / f"{cam_id}.png"), cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                binary_mask = (mask > 127)

                masked_img = img.copy()
                masked_img[~binary_mask] = 0

                rgba = np.dstack((masked_img, mask))
                rgba = cv2.cvtColor(rgba, cv2.COLOR_RGB2BGRA)
                cv2.imwrite(str(image_path / f"{cam_id}.png"), rgba)

                if save_overlays:
                    annotated_path = frame_save_path / "annotated"
                    annotated_path.mkdir(exist_ok=True)
                    save_video_mode_overlay(
                        image_path=image_with_bg_path / f"{cam_id}.png",
                        mask_path=mask_file,
                        output_path=annotated_path / f"{cam_id}.png",
                        prompts=prompts,
                    )

                if save_depth:
                    depth_npy = depth_with_bg_path / f"{cam_id}.npy"
                    if depth_npy.exists():
                        depth_img = np.load(str(depth_npy))
                        depth_img_masked = np.where(binary_mask.astype(bool), depth_img, np.nan)
                        np.save(str(depth_path / f"{cam_id}.npy"), depth_img_masked)

            except Exception as e:
                errors.append(f"Phase 3 - frame {padded_frame_id} cam {cam_id}: {e}")

    if errors:
        print(f"\n{len(errors)} error(s) occurred during processing")


def main():
    image_process_start_time = time.time()
    parser = parse_args()

    prompts = json.loads(parser.sam3_prompts)
    bg_prompts = json.loads(parser.sam3_bg_prompts) if parser.sam3_bg_prompts else None

    default_confidence = prompts[0].get('confidence_threshold', 0.25) if prompts else 0.25

    print("Starting frame processing...")
    print(f"Root path: {parser.root_path}")
    print(f"Base save path: {parser.save_path}")
    print(f"Video mode: {parser.video_mode}")
    if parser.single_camera:
        print(f"Single camera mode: processing only camera {parser.single_camera}")

    lut_map = {}
    if parser.lut_dir is not None and os.path.isdir(parser.lut_dir):
        try:
            lut_map = load_cube_luts_from_dir(parser.lut_dir, row_order=parser.lut_row_order)
            print(f"Loaded {len(lut_map)} LUT(s) from directory: {parser.lut_dir} (row_order={parser.lut_row_order})")
        except Exception as e:
            print(f"Warning: Failed to load LUTs from '{parser.lut_dir}': {e}")

    os.makedirs(parser.save_path, exist_ok=True)

    frame_ids = find_frame_ids(parser.root_path)
    print(f"Found {len(frame_ids)} frames: {frame_ids[:5]}{'...' if len(frame_ids) > 5 else ''}")

    if parser.start_frame is not None:
        frame_ids = [fid for fid in frame_ids if fid >= parser.start_frame]
        print(f"Filtering: start_frame={parser.start_frame} -> {len(frame_ids)} frames remaining")

    if parser.end_frame is not None:
        frame_ids = [fid for fid in frame_ids if fid <= parser.end_frame]
        print(f"Filtering: end_frame={parser.end_frame} -> {len(frame_ids)} frames remaining")

    if len(frame_ids) == 0:
        print("No frames to process after filtering. Exiting.")
        return

    print(f"Will process {len(frame_ids)} frames: {frame_ids[0]} to {frame_ids[-1]}")
    print(f"Skip image conversion: {parser.skip_image_conversion}")

    video_prompt_frame_idx = 0
    if parser.video_mode:
        if parser.video_prompt_frame is not None:
            if parser.video_prompt_frame not in frame_ids:
                raise ValueError(
                    f"video_prompt_frame={parser.video_prompt_frame} is not in the processing range "
                    f"[{frame_ids[0]}, {frame_ids[-1]}]. Available frames: {len(frame_ids)} frames."
                )
            video_prompt_frame_idx = frame_ids.index(parser.video_prompt_frame)
            print(f"Video prompt frame: {parser.video_prompt_frame} (index {video_prompt_frame_idx} in sequence)")
        else:
            print(f"Video prompt frame: {frame_ids[0]} (first frame, default)")

    if parser.video_mode:
        process_all_frames_video_mode(
            frame_ids=frame_ids,
            root_path=parser.root_path,
            pose_path=parser.pose_path,
            base_save_path=parser.save_path,
            save_depth=parser.save_depth,
            lut_map=lut_map,
            lut_input_order=parser.lut_input_order,
            lut_axes=parser.lut_axes,
            prompts=prompts,
            min_component_ratio=parser.sam3_min_component_ratio,
            video_prompt_frame_idx=video_prompt_frame_idx,
            skip_image_conversion=parser.skip_image_conversion,
            morph_close_size=parser.sam3_morph_close_size,
            save_overlays=not parser.no_overlays,
            no_preload=parser.no_preload,
            single_camera=parser.single_camera,
        )
    else:
        if not parser.skip_image_conversion:
            print("Phase 1: Extracting images for all frames...")

            extraction_successful = 0
            extraction_failed = 0

            for frame_id in tqdm(frame_ids, desc="Extracting frames"):
                success = extract_frame_images(
                    frame_id=frame_id,
                    root_path=parser.root_path,
                    pose_path=parser.pose_path,
                    base_save_path=parser.save_path,
                    save_depth=parser.save_depth,
                    lut_map=lut_map,
                    lut_input_order=parser.lut_input_order,
                    lut_axes=parser.lut_axes,
                    single_camera=parser.single_camera,
                )
                if success:
                    extraction_successful += 1
                else:
                    extraction_failed += 1

            print(f"Phase 1 complete: {extraction_successful} successful, {extraction_failed} failed")
        else:
            print("Phase 1: SKIPPED (--skip_image_conversion)")
            print("Assuming images exist in images_with_bg/ and depth in depth_with_bg/")

            validate_existing_images(frame_ids, parser.save_path, parser.pose_path, parser.save_depth, parser.single_camera)

        print("Phase 2: Segmentation and RGBA image creation...")

        print("Initializing SAM3 model (frame-by-frame mode)...")
        sam3_extractor = SAM3MaskExtractor(confidence_threshold=default_confidence)

        successful = 0
        failed = 0

        for frame_id in tqdm(frame_ids, desc="Segmenting frames"):
            success = segment_and_create_rgba(
                frame_id=frame_id,
                pose_path=parser.pose_path,
                base_save_path=parser.save_path,
                save_depth=parser.save_depth,
                sam3_extractor=sam3_extractor,
                prompts=prompts,
                bg_prompts=bg_prompts,
                bg_subtract_threshold=parser.sam3_bg_subtract_threshold,
                min_fallback_score=parser.sam3_min_fallback_score,
                min_component_ratio=parser.sam3_min_component_ratio,
                morph_close_size=parser.sam3_morph_close_size,
                save_overlays=not parser.no_overlays,
                single_camera=parser.single_camera,
            )
            if success:
                successful += 1
            else:
                failed += 1

        print(f"\nPhase 2 complete!")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total: {len(frame_ids)}")

    image_process_end_time = time.time()
    total_image_process_time = image_process_end_time - image_process_start_time
    print(f"\nImage and mask processing completed in {total_image_process_time/3600:.2f} hours")

if __name__ == "__main__":
    main()
