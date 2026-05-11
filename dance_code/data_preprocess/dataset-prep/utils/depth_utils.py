import numpy as np
import matplotlib


def visualize_depth(depth: np.ndarray,
                    depth_min=None,
                    depth_max=None,
                    percentile=0.5,
                    ret_minmax=False,
                    cmap='brg',
                    mask: np.ndarray | None = None):
    if mask is not None:
        sel = mask.astype(bool) & np.isfinite(depth)
    else:
        sel = np.isfinite(depth)
    if not np.any(sel):
        sel = np.isfinite(depth)
    if depth_min is None:
        depth_min = np.min(depth[sel])
    if depth_max is None:
        depth_max = np.max(depth[sel])
    if depth_min == depth_max:
        depth_min = depth_min - 1e-6
        depth_max = depth_max + 1e-6
    cm = matplotlib.colormaps[cmap]
    try:
        cm = cm.with_extremes(bad=(0, 0, 0, 1))
    except Exception:
        try:
            cm.set_bad((0, 0, 0, 1))
        except Exception:
            pass
    valid = sel & (depth >= depth_min) & (depth <= depth_max)
    norm = (depth.astype(np.float32) - float(depth_min)) / float(depth_max - depth_min)
    norm[~valid] = np.nan
    img_colored_np = cm(norm, bytes=False)[..., 0:3]
    img_colored_np = (img_colored_np * 255.0).astype(np.uint8)
    if ret_minmax:
        return img_colored_np, depth_min, depth_max
    else:
        return img_colored_np


def project_depth(points_3d, intrinsics, height, width):
    proj = np.dot(intrinsics, points_3d.T).T
    z_val = proj[:, 2]
    pts_2d = proj[:, :2] / proj[:, 2:3]

    u = pts_2d[:, 0]
    v = pts_2d[:, 1]

    depth_map = np.full((height, width), np.nan, dtype=np.float32)

    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    in_bounds = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(z_val) & (z_val > 0) & in_bounds

    if not np.any(valid):
        return depth_map

    ui = ui[valid]
    vi = vi[valid]
    z_valid = z_val[valid]

    flat_idx = vi * width + ui
    order = np.argsort(flat_idx, kind='mergesort')
    flat_sorted = flat_idx[order]
    z_sorted = z_valid[order]
    unique_flat, start_idx = np.unique(flat_sorted, return_index=True)
    min_z = np.minimum.reduceat(z_sorted, start_idx)

    vi_u = (unique_flat // width).astype(np.int64)
    ui_u = (unique_flat % width).astype(np.int64)
    depth_map[vi_u, ui_u] = min_z.astype(np.float32)

    return depth_map
