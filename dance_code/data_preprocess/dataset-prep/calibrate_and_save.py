import os
import re
import sys
import pickle
from tqdm import tqdm
import argparse
import numpy as np
import cv2
import yaml

from utils.prepare_data import *
from utils.structure_v2 import *
from utils.calibration_utils import *


def run_match(root_path, output_dir, corner_threshold=16, rms_threshold=0.4):
    print(f"Running calibration matching for {root_path} to {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    pattern = re.compile(r'^(\d+)-COLOR\.(\d+)\.raw$')

    board, detector = get_board_and_detector()
    result_dict = {}
    for filename in tqdm(os.listdir(root_path), desc="Processing frames", file=sys.stdout, miniters=1000):
        match = pattern.match(filename)
        if not match:
            continue
        camera_series, frame_id = match.groups()
        frame_id = int(frame_id)
        cam_id = camera_series[-4:]

        cam_info, vf = get_rotated_cam_info_and_vf(root_path, cam_id, frame_id)
        zero_distortion = np.zeros_like(cam_info.color_distortion)

        cali_result = calibrate_pose_from_board(vf.color_img, cam_info, board, detector,
                                                corner_threshold=corner_threshold,
                                                rms_threshold=rms_threshold,
                                                override_intrinsics=cam_info.color_intrinsics,
                                                override_distortion=zero_distortion,
                                                vf=vf)

        if cali_result is not None:
            frame_str = str(frame_id).zfill(7)

            cali_result['cam_id'] = cam_id
            cali_result['frame_id'] = frame_id
            cali_result['intrinsic'] = cam_info.color_intrinsics
            cali_result['valid_corners_count'] = len(cali_result['charuco_corners'])

            if frame_str not in result_dict:
                result_dict[frame_str] = []
            result_dict[frame_str].append(cali_result)

            output_frame_dir = os.path.join(output_dir, frame_str)
            os.makedirs(output_frame_dir, exist_ok=True)

            img_with_corners = vf.color_img.copy()
            if cali_result['charuco_corners'] is not None and len(cali_result['charuco_corners']) > 0:
                cv2.aruco.drawDetectedCornersCharuco(img_with_corners, cali_result['charuco_corners'], cali_result['charuco_ids'])
            cv2.imwrite(os.path.join(output_frame_dir, f'{cam_id}.png'), cv2.cvtColor(img_with_corners, cv2.COLOR_BGR2RGB))
            with open(os.path.join(output_frame_dir, f'{cam_id}.pkl'), 'wb') as f:
                pickle.dump(cali_result, f)
            with open(os.path.join(output_frame_dir, f'{cam_id}.yaml'), 'w') as f:
                yaml.safe_dump(to_yaml_safe(cali_result), f, default_flow_style=None, width=120, sort_keys=False)

    with open(os.path.join(output_dir, 'result.pkl'), 'wb') as f:
        pickle.dump(result_dict, f)
    with open(os.path.join(output_dir, 'result.yaml'), 'w') as f:
        yaml.safe_dump(to_yaml_safe(result_dict), f, default_flow_style=None, width=120, sort_keys=False)

    total_error, result_count = 0.0, 0
    for frame_str, lst in result_dict.items():
        for cali in lst:
            total_error += cali['reprojection_error']
            result_count += 1
    average_reprojection_error = total_error / max(result_count, 1)
    print(f"Average reprojection error: {average_reprojection_error:.3f}px")


def _save_camera_poses(output_dir, root_path, pose_dict, method_name):
    pose_dir = os.path.join(output_dir, 'poses')
    os.makedirs(pose_dir, exist_ok=True)
    for cam_id, T in pose_dict.items():
        cam_info = CameraInfo.from_meta(get_meta_path(root_path, cam_id))
        K_rot = rotate_intrinsics_90_cw(cam_info.color_intrinsics, cam_info.color_width, cam_info.color_height)
        extrinsics = np.linalg.inv(T) if method_name == 'RANSAC' else T
        sc = SceneCamera(cam_id, K_rot, extrinsics)
        sc.save_as_json(os.path.join(pose_dir, f'{cam_id}.json'))


def _write_log(output_dir, calibration_log):
    with open(os.path.join(output_dir, 'log.yaml'), 'w') as f:
        yaml.safe_dump(to_yaml_safe(calibration_log), f, default_flow_style=None, width=120, sort_keys=False)


def run_merge(root_path, output_dir, result_pkls, target_cam='1246', use_ransac=True):
    calibration_log = {}
    os.makedirs(output_dir, exist_ok=True)
    obs, cams = collect_pairwise_observations(result_pkls)
    init_Ts = init_from_shortest_path(obs, cams, target_cam)

    if use_ransac:
        print("Using RANSAC-based pose graph optimization for calibration merge", flush=True)
        try:
            pairs, edge_weights = build_pairs_canonical(obs)
            Tcw = solve_pose_graph(pairs, cams, target_cam, edge_weights=edge_weights, x0_Ts=init_Ts)
            ok, stats = validate_solution(Tcw, pairs)
            if not ok:
                calibration_log['validation_stats'] = stats
                _write_log(output_dir, calibration_log)
                print(f"RANSAC validation failed: {stats}, falling back to path-based method", flush=True)
                use_ransac = False
            else:
                print(f"RANSAC validation passed: {stats}", flush=True)
                _save_camera_poses(output_dir, root_path, Tcw, 'RANSAC')
                calibration_log['method'] = 'RANSAC-based pose graph optimization'
                calibration_log['validation_stats'] = stats
                _write_log(output_dir, calibration_log)
                print("Pose estimation completed successfully with RANSAC-based pose graph optimization", flush=True)
        except Exception as e:
            print(f"RANSAC method error: {e}")
            print("Falling back to path-based pose estimation", flush=True)
            use_ransac = False

    if not use_ransac:
        print("Using path-based pose estimation for calibration merge", flush=True)
        _save_camera_poses(output_dir, root_path, init_Ts, 'path-based')
        calibration_log['method'] = 'Path-based shortest path'
        _write_log(output_dir, calibration_log)
        print("Pose estimation completed successfully with path-based method", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='match')
    parser.add_argument('--root_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--corner_threshold', type=int, default=16)
    parser.add_argument('--rms_threshold', type=float, default=0.4)
    parser.add_argument('--result_dict', nargs='+', default=[])
    parser.add_argument('--use_ransac', type=bool, default=True,
                        help='Use RANSAC-based pose graph optimization (True) or path-based method (False)')
    args = parser.parse_args()

    if args.task == 'match':
        run_match(args.root_path, args.output_dir,
                  corner_threshold=args.corner_threshold,
                  rms_threshold=args.rms_threshold)

    elif args.task == 'merge':
        run_merge(args.root_path, args.output_dir, args.result_dict, use_ransac=args.use_ransac)
