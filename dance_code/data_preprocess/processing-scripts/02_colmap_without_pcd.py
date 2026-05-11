import os
import re
import argparse
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
dataset_prep_dir = os.path.join(parent_dir, 'dataset-prep')
sys.path.insert(0, dataset_prep_dir)
from utils.structure_v2 import *
from utils.camera_utils import *
from typing import List
import cv2

def parse_args():
    parser = argparse.ArgumentParser(description="Process COLMAP data for a whole sequence")
    parser.add_argument("--root_path", type=str, required=True, help="Root path for the dataset")
    parser.add_argument("--pose_path", type=str, required=True, help="Path to the pose files")
    return parser.parse_args()

def find_frame_ids(root_path):
    frame_ids = []
    for item in os.listdir(root_path):
        item_path = os.path.join(root_path, item)
        if os.path.isdir(item_path) and re.match(r'^\d{7}$', item):
            frame_ids.append(item)
    return sorted(frame_ids)

def save_colmap_data_from_list(scene_cameras: List[SceneCamera], save_folder, height, width):
    os.makedirs(save_folder, exist_ok=True)
    intrinsic_list = []
    extrinsic_list = []
    for i, cam in enumerate(scene_cameras):
        cam_id = cam.cam_id
        img_name = f'{cam_id}.png'
        intrinsic, extrinsic = convert_colmap_pose(cam.intrinsics, cam.extrinsics)
        intrinsic_str = " ".join(map(str, intrinsic))
        extrinsic_str = " ".join(map(str, extrinsic))
        intrinsic_list.append(f"{i+1} PINHOLE {width} {height} {intrinsic_str}")
        extrinsic_list.append(f"{i+1} {extrinsic_str} {i+1} {img_name}")
        extrinsic_list.append("")

    intrinsic_list.append("")
    extrinsic_list.append("")
    pose_path = os.path.join(save_folder, "sparse/0")
    os.makedirs(pose_path, exist_ok=True)
    with open(os.path.join(pose_path, "cameras.txt"), 'w') as f:
        f.write("\n".join(intrinsic_list))
    with open(os.path.join(pose_path, "images.txt"), 'w') as f:
        f.write("\n".join(extrinsic_list))

def process_all_frames(root_path, pose_path):
    frame_ids = find_frame_ids(root_path)
    print(f"Found {len(frame_ids)} frames to process")

    for frame_id_str in frame_ids:
        frame_id_int = int(frame_id_str)
        frame_path = os.path.join(root_path, frame_id_str)
        colmap_save_path = frame_path

        print(f"Processing frame {frame_id_str} (frame_id={frame_id_int})...")
        print(f"Generating COLMAP data...")
        try:
            img_path = os.path.join(frame_path, 'images')

            cam_ids = [c.split('.')[0] for c in os.listdir(pose_path)]
            scene_cameras = []

            first_img_path = os.path.join(img_path, f'{cam_ids[0]}.png')
            first_img = cv2.imread(first_img_path)
            if first_img is None:
                raise FileNotFoundError(f"Cannot read image file: {first_img_path}")
            height, width = first_img.shape[:2]

            for cam_id in cam_ids:
                sc = SceneCamera.load_from_json(os.path.join(pose_path, f'{cam_id}.json'), cam_id)
                scene_cameras.append(sc)

            os.makedirs(colmap_save_path, exist_ok=True)
            save_colmap_data_from_list(scene_cameras, colmap_save_path, height, width)

            print(f"Successfully generated COLMAP data for frame {frame_id_str}")
        except Exception as e:
            print(f"Error generating COLMAP data for frame {frame_id_str}: {e}")

if __name__ == "__main__":
    args = parse_args()
    process_all_frames(args.root_path, args.pose_path)
