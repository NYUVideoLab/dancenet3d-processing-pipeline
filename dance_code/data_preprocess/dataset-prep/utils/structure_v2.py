import numpy as np
import cv2
import os
import json
from dataclasses import dataclass
from typing import Optional

from utils.prepare_data import read_meta_data, read_color_image, read_depth_image, read_mask_image, build_point_cloud_from_depth
from utils.depth_utils import project_depth


@dataclass
class CameraInfo:
    cam_series: str

    color_intrinsics: np.ndarray
    color_distortion: np.ndarray
    color_height: int
    color_width: int
    color_offset_extrinsics: np.ndarray

    depth_intrinsics: np.ndarray
    depth_scale: float
    depth_height: int
    depth_width: int

    @classmethod
    def from_meta(cls, meta_path):
        meta_info = read_meta_data(meta_path)
        return cls(**meta_info)

    @property
    def get_cam_id(self):
        return self.cam_series[-4:]

    @property
    def get_distortion(self):
        return self.color_distortion

    @property
    def get_intrinsics(self):
        return self.color_intrinsics

    @property
    def get_extrinsics(self):
        return self.color_offset_extrinsics

    def export_scene_camera(self):
        sc = SceneCamera(self.get_cam_id, self.get_intrinsics, self.get_extrinsics)
        return sc


@dataclass
class ViewFrame:
    cam_id: str
    frame_id: str
    color_img: Optional[np.ndarray] = None
    depth_img: Optional[np.ndarray] = None
    mask_img: Optional[np.ndarray] = None

    @classmethod
    def load_from_path(cls, cam_info: CameraInfo, color_path, mask_path=None, load_depth=True):
        vf_data = cls(cam_info.get_cam_id, color_path.split('/')[-1].split('.')[1])
        vf_data.color_img = read_color_image(color_path, cam_info.color_height, cam_info.color_width)
        vf_data.mask_img = read_mask_image(mask_path) if mask_path is not None else None

        if load_depth:
            try:
                depth_path = color_path.replace('COLOR', 'DEPTH')
                if os.path.exists(depth_path):
                    vf_data.depth_img = read_depth_image(depth_path, cam_info.depth_scale, cam_info.depth_height, cam_info.depth_width)
                else:
                    print(f"Warning: Depth file not found: {depth_path}")
                    vf_data.depth_img = None
            except Exception as e:
                print(f"Warning: Failed to load depth image: {e}")
                vf_data.depth_img = None
        else:
            vf_data.depth_img = None

        return vf_data

    def save_color_image(self, save_path):
        bgr_img = cv2.cvtColor(self.color_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, bgr_img)

    def get_undistorted_color_image(self, cam_info: CameraInfo):
        return cv2.undistort(self.color_img, cam_info.color_intrinsics, cam_info.color_distortion)


def warp_xyz(xyz, offset_extrinsics):
    xyz_homogeneous = np.hstack((xyz, np.ones((xyz.shape[0], 1))))
    xyz_world = np.dot(xyz_homogeneous, offset_extrinsics.T)
    xyz_world = xyz_world[:, :3]
    return xyz_world


def get_depth_in_color_space(vf: ViewFrame, cam_info: CameraInfo):
    depth_xyz, depth_mask = build_point_cloud_from_depth(vf.depth_img, cam_info.depth_intrinsics, min_depth=0.5, max_depth=2, ret_mask=True)
    color_xyz = warp_xyz(depth_xyz, cam_info.color_offset_extrinsics)
    height, width = vf.color_img.shape[:2]
    color_space_depth = project_depth(color_xyz, cam_info.color_intrinsics, height, width)
    return color_space_depth


@dataclass
class SceneCamera:
    cam_id: str
    intrinsics: np.ndarray
    extrinsics: np.ndarray

    def get_rescaled_cam(self, sx, sy):
        new_intr = self.intrinsics.copy()
        new_intr[0, 0] *= sx
        new_intr[1, 1] *= sy
        new_intr[0, 2] *= sx
        new_intr[1, 2] *= sy
        new_extr = self.extrinsics.copy()
        new_extr[:3, :] = self.extrinsics[:3, :]
        return SceneCamera(self.cam_id, new_intr, new_extr)

    def save_as_json(self, save_path):
        cam_info = {
            'intrinsic': self.intrinsics.reshape(1, 1, 3, 3).tolist(),
            'H_c2w': self.extrinsics.reshape(1, 1, 4, 4).tolist()
        }
        with open(save_path, 'w') as f:
            json.dump(cam_info, f, indent=4)

    @property
    def get_projection_matrix(self):
        c2w = self.extrinsics
        w2c = np.linalg.inv(c2w)
        return np.dot(self.intrinsics, w2c[:3, :])

    @staticmethod
    def load_from_json(load_path, cam_id):
        with open(load_path, 'r') as f:
            cam_info = json.load(f)
        intrinsics = np.array(cam_info['intrinsic'][0][0])
        extrinsics = np.array(cam_info['H_c2w'][0][0])
        return SceneCamera(cam_id, intrinsics, extrinsics)
