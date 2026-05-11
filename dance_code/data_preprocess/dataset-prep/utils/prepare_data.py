import numpy as np
import cv2
import os
import json

from utils.cam_info import cam_series


def read_meta_data(meta_path):
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    cam_series_id = meta_path.split('/')[-1].split('-')[0]

    try:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in metadata file {meta_path}: {e}")
    except Exception as e:
        raise IOError(f"Failed to read metadata file {meta_path}: {e}")

    try:
        color_intrinsics = meta['color_intrinsics']
        color_intrinsic_matrix = np.array(
            [[color_intrinsics['fx'], 0, color_intrinsics['ppx']],
             [0, color_intrinsics['fy'], color_intrinsics['ppy']],
             [0, 0, 1]])
        color_height = meta['color_intrinsics']['height']
        color_width = meta['color_intrinsics']['width']

        distortion_coeffs = [color_intrinsics['k1'], color_intrinsics['k2'], color_intrinsics['p1'], color_intrinsics['p2'], color_intrinsics['k3']]
        distortion_coeffs = np.array(distortion_coeffs)
        intrinsics = meta['depth_intrinsics']
        intrinsic_matrix = np.array([[intrinsics['fx'], 0, intrinsics['ppx']],
                                     [0, intrinsics['fy'], intrinsics['ppy']],
                                     [0, 0, 1]])
        depth_height = meta['depth_intrinsics']['height']
        depth_width = meta['depth_intrinsics']['width']
        depth_scale = meta['depth_scale']
        color_offset_extrinsics = meta['color_offset_extrinsics']
        R = np.array([[color_offset_extrinsics['r00'], color_offset_extrinsics['r01'], color_offset_extrinsics['r02']],
                      [color_offset_extrinsics['r10'], color_offset_extrinsics['r11'], color_offset_extrinsics['r12']],
                      [color_offset_extrinsics['r20'], color_offset_extrinsics['r21'], color_offset_extrinsics['r22']]])
        T = np.array([color_offset_extrinsics['t0'], color_offset_extrinsics['t1'], color_offset_extrinsics['t2']])
        extrinsics = np.eye(4)
        extrinsics[:3, :3] = R
        extrinsics[:3, 3] = T
    except KeyError as e:
        raise ValueError(f"Missing required field in metadata {meta_path}: {e}")

    return dict(
        cam_series=cam_series_id,

        color_intrinsics=color_intrinsic_matrix,
        color_distortion=distortion_coeffs,
        color_height=color_height,
        color_width=color_width,
        color_offset_extrinsics=extrinsics,

        depth_height=depth_height,
        depth_width=depth_width,
        depth_scale=depth_scale,
        depth_intrinsics=intrinsic_matrix,
    )


def read_depth_image(raw_depth_path, depth_scale, height=720, width=1280):
    if not os.path.exists(raw_depth_path):
        raise FileNotFoundError(f"Depth file not found: {raw_depth_path}")

    try:
        depth = np.fromfile(raw_depth_path, dtype=np.uint16)
        expected_size = height * width
        if depth.size != expected_size:
            raise ValueError(f"Depth file size mismatch. Expected {expected_size} pixels, got {depth.size}")

        depth = depth.reshape(height, width)
        depth = depth.astype(np.float32)
        depth *= depth_scale
        return depth
    except Exception as e:
        raise IOError(f"Failed to read depth image {raw_depth_path}: {e}")


def read_color_image(raw_color_path, height=800, width=1280):
    if not os.path.exists(raw_color_path):
        raise FileNotFoundError(f"Color file not found: {raw_color_path}")

    try:
        raw_img = np.fromfile(raw_color_path, dtype=np.uint8)
        expected_size = height * width * 2
        if raw_img.size != expected_size:
            raise ValueError(f"Color file size mismatch. Expected {expected_size} bytes, got {raw_img.size}")

        raw_img = raw_img.reshape(height, width, 2)
        bgr_img = cv2.cvtColor(raw_img, cv2.COLOR_YUV2BGR_YUY2)
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        return rgb_img
    except Exception as e:
        raise IOError(f"Failed to read color image {raw_color_path}: {e}")


def read_mask_image(mask_path):
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to load mask image: {mask_path}")

    mask = mask > 128
    return mask


def get_meta_path(root_path, cam_id):
    cam_series_id = cam_series[cam_id]
    return os.path.join(root_path, 'meta_data', f'{cam_series_id}-MODEL.json')


def get_color_raw_path(root_path, frame_id, cam_id, version=2):
    frame_str = str(frame_id).zfill(7)
    cam_series_id = cam_series[cam_id]
    if version == 1:
        color_raw_path = os.path.join(root_path, f'{cam_series_id}-COLOR.{frame_str}.raw')
    else:
        color_raw_path = os.path.join(root_path, 'raw_data', f'{cam_series_id}-COLOR.{frame_str}.raw')
    return color_raw_path


def build_point_cloud_from_depth(depth_img: np.ndarray,
                                 depth_intrinsics_matrix: np.ndarray,
                                 min_depth=None,
                                 max_depth=None,
                                 ret_mask=False):
    depth = depth_img.astype(np.float32)
    mask = np.ones_like(depth, dtype=np.bool_)
    if min_depth is not None:
        mask &= depth >= min_depth
    if max_depth is not None:
        mask &= depth <= max_depth

    HEIGHT, WIDTH = depth_img.shape[:2]
    x = np.arange(0, WIDTH)
    y = np.arange(0, HEIGHT)
    x, y = np.meshgrid(x, y)

    x = (x - depth_intrinsics_matrix[0, 2]) * depth / depth_intrinsics_matrix[0, 0]
    y = (y - depth_intrinsics_matrix[1, 2]) * depth / depth_intrinsics_matrix[1, 1]

    xyz = np.stack((x, y, depth), axis=-1)
    xyz = xyz.astype(np.float32)[mask]

    if ret_mask:
        return xyz, mask
    else:
        return xyz


def load_cube_luts_from_dir(lut_dir: str, row_order: str = 'rgb'):
    if not os.path.isdir(lut_dir):
        raise FileNotFoundError(f"LUT directory not found: {lut_dir}")
    lut_map = {}
    for fname in os.listdir(lut_dir):
        if not fname.lower().endswith('.cube'):
            continue
        stem = os.path.splitext(fname)[0]
        full_path = os.path.join(lut_dir, fname)
        try:
            lut_map[stem] = load_cube_lut(full_path, row_order=row_order)
        except Exception as e:
            print(f"Warning: failed to load LUT '{full_path}': {e}")
    return lut_map


def load_cube_lut(cube_path, row_order: str = 'rgb'):
    row_order = row_order.lower()
    valid_orders = ('rgb', 'rbg', 'grb', 'gbr', 'brg', 'bgr')
    if row_order not in valid_orders:
        raise ValueError(f"Unsupported row_order: {row_order}")
    size = None
    domain_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    domain_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    table = []
    with open(cube_path, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            up = s.upper()
            if up.startswith('TITLE'):
                continue
            if up.startswith('DOMAIN_MIN'):
                parts = s.split()
                domain_min = np.array([float(parts[-3]), float(parts[-2]), float(parts[-1])], dtype=np.float32)
                continue
            if up.startswith('DOMAIN_MAX'):
                parts = s.split()
                domain_max = np.array([float(parts[-3]), float(parts[-2]), float(parts[-1])], dtype=np.float32)
                continue
            if up.startswith('LUT_3D_SIZE'):
                parts = s.split()
                size = int(parts[-1])
                continue
            parts = s.split()
            if len(parts) >= 3:
                table.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if size is None:
        n = len(table)
        inferred = round(n ** (1.0 / 3.0))
        if inferred ** 3 != n:
            raise ValueError(f"Cannot infer LUT size from {n} rows in {cube_path}")
        size = inferred
    expected = size ** 3
    if len(table) < expected:
        raise ValueError(f"Incomplete LUT: expected {expected} rows, found {len(table)} in {cube_path}")
    data = np.asarray(table[:expected], dtype=np.float32)

    fastest_to_slowest = list(row_order)
    slowest_to_fastest = fastest_to_slowest[::-1]

    lut_raw = data.reshape((size, size, size, 3))

    shape_names = slowest_to_fastest
    transpose_order = [shape_names.index('r'), shape_names.index('g'), shape_names.index('b'), 3]
    lut = np.transpose(lut_raw, axes=transpose_order)
    return {
        'lut': lut,
        'size': size,
        'domain_min': domain_min,
        'domain_max': domain_max,
    }


def apply_3d_lut_rgb(image_rgb, lut_info):
    if lut_info is None:
        return image_rgb
    lut = lut_info['lut']
    size = lut_info['size']
    domain_min = lut_info['domain_min']
    domain_max = lut_info['domain_max']
    img = image_rgb.astype(np.float32) / 255.0
    dom_range = np.clip(domain_max - domain_min, 1e-6, None)
    img_norm = (img - domain_min) / dom_range
    img_norm = np.clip(img_norm, 0.0, 1.0)
    coord = img_norm * (size - 1)
    i0 = np.floor(coord).astype(np.int32)
    i1 = np.clip(i0 + 1, 0, size - 1)
    f = coord - i0
    fr = f[:, :, 0:1]
    fg = f[:, :, 1:2]
    fb = f[:, :, 2:2+1]
    r0 = i0[:, :, 0]
    g0 = i0[:, :, 1]
    b0 = i0[:, :, 2]
    r1 = i1[:, :, 0]
    g1 = i1[:, :, 1]
    b1 = i1[:, :, 2]
    c000 = lut[r0, g0, b0]
    c001 = lut[r0, g0, b1]
    c010 = lut[r0, g1, b0]
    c011 = lut[r0, g1, b1]
    c100 = lut[r1, g0, b0]
    c101 = lut[r1, g0, b1]
    c110 = lut[r1, g1, b0]
    c111 = lut[r1, g1, b1]
    c00 = c000 * (1 - fb) + c001 * fb
    c01 = c010 * (1 - fb) + c011 * fb
    c10 = c100 * (1 - fb) + c101 * fb
    c11 = c110 * (1 - fb) + c111 * fb
    c0 = c00 * (1 - fg) + c01 * fg
    c1 = c10 * (1 - fg) + c11 * fg
    out = c0 * (1 - fr) + c1 * fr
    out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out


def apply_3d_lut(image, lut_info, input_order='bgr', lut_axes='rgb'):
    if lut_info is None:
        return image
    order = input_order.lower()
    axes = lut_axes.lower()
    if order not in ('rgb', 'bgr'):
        raise ValueError(f"Unsupported input_order: {input_order}")
    if axes not in ('rgb', 'rbg', 'grb', 'gbr', 'brg', 'bgr'):
        raise ValueError(f"Unsupported lut_axes: {lut_axes}")

    if order == 'bgr':
        img_rgb = image[:, :, ::-1]
    else:
        img_rgb = image

    img_rgb_f = img_rgb.astype(np.float32) / 255.0

    ch_map = {'r': img_rgb_f[:, :, 0:1], 'g': img_rgb_f[:, :, 1:2], 'b': img_rgb_f[:, :, 2:3]}

    coord = np.concatenate([ch_map[c] for c in axes], axis=2)

    axes_idx = {c: i for i, c in enumerate(axes)}
    coord_canonical = np.concatenate([
        coord[:, :, axes_idx['r']:axes_idx['r']+1],
        coord[:, :, axes_idx['g']:axes_idx['g']+1],
        coord[:, :, axes_idx['b']:axes_idx['b']+1],
    ], axis=2)

    lut = lut_info['lut']
    size = lut_info['size']
    domain_min = lut_info['domain_min']
    domain_max = lut_info['domain_max']
    dom_range = np.clip(domain_max - domain_min, 1e-6, None)
    img_norm = (coord_canonical - domain_min) / dom_range
    img_norm = np.clip(img_norm, 0.0, 1.0)
    coord_scaled = img_norm * (size - 1)
    i0 = np.floor(coord_scaled).astype(np.int32)
    i1 = np.clip(i0 + 1, 0, size - 1)
    f = coord_scaled - i0
    fr = f[:, :, 0:1]
    fg = f[:, :, 1:2]
    fb = f[:, :, 2:3]
    r0 = i0[:, :, 0]
    g0 = i0[:, :, 1]
    b0 = i0[:, :, 2]
    r1 = i1[:, :, 0]
    g1 = i1[:, :, 1]
    b1 = i1[:, :, 2]
    c000 = lut[r0, g0, b0]
    c001 = lut[r0, g0, b1]
    c010 = lut[r0, g1, b0]
    c011 = lut[r0, g1, b1]
    c100 = lut[r1, g0, b0]
    c101 = lut[r1, g0, b1]
    c110 = lut[r1, g1, b0]
    c111 = lut[r1, g1, b1]
    c00 = c000 * (1 - fb) + c001 * fb
    c01 = c010 * (1 - fb) + c011 * fb
    c10 = c100 * (1 - fb) + c101 * fb
    c11 = c110 * (1 - fb) + c111 * fb
    c0 = c00 * (1 - fg) + c01 * fg
    c1 = c10 * (1 - fg) + c11 * fg
    out_rgb = c0 * (1 - fr) + c1 * fr
    out_rgb = np.clip(out_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)

    if order == 'bgr':
        return out_rgb[:, :, ::-1]
    else:
        return out_rgb
