import math
import cv2
import numpy as np
import cv2.aruco as aruco
from scipy.optimize import least_squares
from collections import defaultdict
from itertools import combinations
import pickle
from scipy.spatial.transform import Rotation as R
from utils.structure_v2 import CameraInfo, ViewFrame
from utils.prepare_data import get_meta_path, get_color_raw_path


def rotate_intrinsics_90_cw(K: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
    K = K.copy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    K_rot = np.zeros_like(K)
    K_rot[0, 0] = fy
    K_rot[1, 1] = fx
    K_rot[0, 2] = orig_h - 1 - cy
    K_rot[1, 2] = cx
    K_rot[2, 2] = 1.0
    return K_rot


def get_relative_pose(source_pose, target_pose):
    t_relative = target_pose @ np.linalg.inv(source_pose)
    return t_relative


def get_board_and_detector():
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    square_length = 4.0 * 0.0254
    marker_length = 2.5 * 0.0254

    squaresX = 8
    squaresY = 5

    charuco_board = aruco.CharucoBoard((squaresX, squaresY), square_length, marker_length, aruco_dict)
    aruco_dict = charuco_board.getDictionary()
    detector_params = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(aruco_dict, detector_params)

    return charuco_board, detector


def calibrate_pose_from_board(img, cam_info: CameraInfo,
                              board, detector, corner_threshold=16, rms_threshold=0.4,
                              override_intrinsics: np.ndarray = None,
                              override_distortion: np.ndarray = None,
                              vf: ViewFrame = None):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    marker_corners, marker_ids, rejected = detector.detectMarkers(gray)
    if marker_corners is None or len(marker_corners) == 0:
        return None

    K = override_intrinsics if override_intrinsics is not None else cam_info.color_intrinsics
    D = override_distortion if override_distortion is not None else cam_info.color_distortion
    try:
        aruco.refineDetectedMarkers(
            image=gray,
            board=board,
            detectedCorners=marker_corners,
            detectedIds=marker_ids,
            rejectedCorners=rejected,
            cameraMatrix=K,
            distCoeffs=D
        )
    except Exception as e:
        print(f"Error refining detected markers: {e}")
        pass

    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    for cset in marker_corners:
        cv2.cornerSubPix(gray, cset, (5, 5), (-1, -1), term)

    retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        markerCorners=marker_corners,
        markerIds=marker_ids,
        image=gray,
        board=board
    )

    if charuco_corners is None or len(charuco_corners) < corner_threshold:
        print(f"Not enough corners found. # corners: {0 if charuco_corners is None else len(charuco_corners)}. Camera ID: {vf.cam_id}. Frame ID: {vf.frame_id}")
        return None

    charuco_corners = charuco_corners.astype(np.float32)
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray, charuco_corners, (3, 3), (-1, -1), term)

    ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
        charuco_corners, charuco_ids, board, K, D, None, None
    )
    if not ok:
        return None

    Rm, _ = cv2.Rodrigues(rvec)
    obj = board.getChessboardCorners().astype(np.float32)
    used_obj = obj[charuco_ids.flatten().astype(int)]
    proj, _ = cv2.projectPoints(used_obj, rvec, tvec, K, D)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - charuco_corners.reshape(-1, 2), axis=1)
    rms = float(np.sqrt(np.mean(err**2)))
    if not np.isfinite(rms) or rms > rms_threshold:
        print(f"Reprojection error is too high: {rms} px. Camera ID: {vf.cam_id}. Frame ID: {vf.frame_id}")
        return None

    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = Rm
    extrinsic[:3, 3] = tvec.flatten()
    extrinsic[3, 3] = 1.0

    return dict(
        extrinsic=extrinsic,
        charuco_corners=charuco_corners,
        charuco_ids=charuco_ids,
        marker_corners=marker_corners,
        marker_ids=marker_ids,
        rvec=rvec,
        tvec=tvec,
        reprojection_error=rms,
    )


def to_json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (np.generic,)):
        return obj.item()

    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(x) for x in obj]

    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}

    return obj


def rotate_distortion_90_cw(distortion):
    dist = distortion.copy()
    if len(dist) >= 4:
        p1 = dist[2]
        p2 = dist[3]
        dist[2] = -p2
        dist[3] = p1
    return dist


def get_rotated_cam_info_and_vf(root_path, cam_id, frame_id):
    cam_info = CameraInfo.from_meta(get_meta_path(root_path, cam_id))
    vf = ViewFrame.load_from_path(cam_info=cam_info,
                                  color_path=get_color_raw_path(root_path, frame_id, cam_id, version=1),
                                  load_depth=True)

    cam_info.depth_intrinsics = rotate_intrinsics_90_cw(cam_info.depth_intrinsics,
                                                        orig_w=cam_info.depth_width,
                                                        orig_h=cam_info.depth_height)
    vf.depth_img = cv2.rotate(vf.depth_img, cv2.ROTATE_90_CLOCKWISE)
    cam_info.depth_width, cam_info.depth_height = cam_info.depth_height, cam_info.depth_width

    undistorted_img = cv2.undistort(vf.color_img, cam_info.color_intrinsics, cam_info.color_distortion)

    rotated_img = cv2.rotate(undistorted_img, cv2.ROTATE_90_CLOCKWISE)
    K_rot = rotate_intrinsics_90_cw(cam_info.color_intrinsics,
                                    orig_w=cam_info.color_width,
                                    orig_h=cam_info.color_height)
    cam_info.color_intrinsics = K_rot

    vf.color_img = rotated_img
    cam_info.color_width, cam_info.color_height = cam_info.color_height, cam_info.color_width
    return cam_info, vf


def to_yaml_safe(obj, float_precision=6, squeeze_singletons=True, nan_to_none=True):
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        if nan_to_none and not math.isfinite(x):
            return None
        return round(x, float_precision)

    if isinstance(obj, np.ndarray):
        arr = np.squeeze(obj) if squeeze_singletons else obj
        return to_yaml_safe(arr.tolist(), float_precision, squeeze_singletons, nan_to_none)

    if isinstance(obj, dict):
        return {str(k): to_yaml_safe(v, float_precision, squeeze_singletons, nan_to_none)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_yaml_safe(x, float_precision, squeeze_singletons, nan_to_none) for x in obj]

    return obj


def validate_solution(Tcw, pairs, rot_p95_deg=2.5, trans_p95_mm=15, edge_weights=None):
    errs_rot_deg, errs_trans_mm = [], []
    for (i, j), T_ij in pairs.items():
        Ti, Tj = Tcw[i], Tcw[j]
        d = se3_log(T_ij @ Ti @ np.linalg.inv(Tj))
        errs_rot_deg.append(np.degrees(np.linalg.norm(d[:3])))
        errs_trans_mm.append(1000.0*np.linalg.norm(d[3:]))
    if not errs_rot_deg:
        return False, dict(reason="no_edges")
    r95, t95 = np.percentile(errs_rot_deg, 95), np.percentile(errs_trans_mm, 95)

    if edge_weights:
        ws = np.array([edge_weights.get(k, 1.0) for k in pairs.keys()])
        wr = np.percentile(np.repeat(errs_rot_deg, np.clip((ws/ws.mean()*10).astype(int), 1, 50)), 95)
        wt = np.percentile(np.repeat(errs_trans_mm, np.clip((ws/ws.mean()*10).astype(int), 1, 50)), 95)
        print(f"[validate] p95 (unweighted) rot={r95:.2f}° trans={t95:.1f}mm; (weighted) rot={wr:.2f}° trans={wt:.1f}mm", flush=True)

    ok = (r95 <= rot_p95_deg) and (t95 <= trans_p95_mm)
    return ok, dict(r95=r95, t95=t95, n_edges=len(pairs))


def se3_log(T):
    Rm, t = T[:3, :3], T[:3, 3]
    rotvec = R.from_matrix(Rm).as_rotvec()
    return np.hstack((rotvec, t))


def se3_exp(xi):
    rotvec, t = xi[:3], xi[3:]
    Rm = R.from_rotvec(rotvec).as_matrix()
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = t
    return T


def geodesic_dist(Ta, Tb):
    dT = np.linalg.inv(Ta) @ Tb
    drot = np.linalg.norm(R.from_matrix(dT[:3, :3]).as_rotvec(), ord=2)
    dtrans = np.linalg.norm(dT[:3, 3])
    return np.degrees(drot), dtrans


def average_se3(transforms, weights):
    Q = np.zeros((4, 4))
    t_acc = np.zeros(3)
    wsum = 0.0

    qref = R.from_matrix(transforms[0][:3, :3]).as_quat()

    for T, w in zip(transforms, weights):
        q = R.from_matrix(T[:3, :3]).as_quat()
        if np.dot(q, qref) < 0.0:
            q = -q
        q = q / np.linalg.norm(q)
        Q += w * np.outer(q, q)
        t_acc += w * T[:3, 3]
        wsum += w

    eigvals, eigvecs = np.linalg.eigh(Q)
    qmean = eigvecs[:, np.argmax(eigvals)]
    qmean = qmean / np.linalg.norm(qmean)
    Rmean = R.from_quat(qmean).as_matrix()
    tmean = t_acc / max(1e-9, wsum)

    Tm = np.eye(4)
    Tm[:3, :3] = Rmean
    Tm[:3, 3] = tmean
    return Tm


def collect_pairwise_observations(result_pkls):
    obs = defaultdict(list)
    cams = set()
    for result_pkl in result_pkls:
        with open(result_pkl, 'rb') as f:
            result_dict = pickle.load(f)
        for frame_str, cali_results_list in result_dict.items():
            frame_cam_map = {result['cam_id']: result for result in cali_results_list if result.get("extrinsic") is not None}
            ids = sorted(frame_cam_map.keys())
            cams.update(ids)
            for a, b in combinations(ids, 2):
                ext_a = frame_cam_map[a]['extrinsic']
                ext_b = frame_cam_map[b]['extrinsic']
                T_ab = get_relative_pose(ext_a, ext_b)
                T_ba = np.linalg.inv(T_ab)
                n_corners_a = frame_cam_map[a]['valid_corners_count']
                n_corners_b = frame_cam_map[b]['valid_corners_count']
                n_corners = min(n_corners_a, n_corners_b)
                ra = frame_cam_map[a]['reprojection_error']
                rb = frame_cam_map[b]['reprojection_error']
                rms = (ra + rb) * 0.5
                obs[(a, b)].append(dict(T_ij=T_ab, rms_px=rms, n_corners=n_corners, frame=frame_str))
                obs[(b, a)].append(dict(T_ij=T_ba, rms_px=rms, n_corners=n_corners, frame=frame_str))
    return obs, cams


def compute_consensus_score(inliers, total_count, q_func, mode='hybrid'):
    if len(inliers) < 3:
        return -float('inf')

    n_inliers = len(inliers)
    inlier_ratio = n_inliers / total_count
    quality_sum = sum(q_func(o) for o in inliers)

    if mode == 'count':
        return float(n_inliers)
    elif mode == 'quality':
        return quality_sum
    else:
        quality_mean = quality_sum / n_inliers
        return 0.80 * inlier_ratio + 0.20 * quality_mean


def pairwise_consensus(obs_list, rot_th_deg=1.0, trans_th_mm=10.0,
                       n_seeds=5, score_mode='hybrid'):
    if not obs_list:
        return None, [], 0.0

    if len(obs_list) < 3:
        return None, [], 0.0

    def q(o):
        return (min(o['n_corners'], 28) / 28.0) / max(0.2, o['rms_px'])

    sorted_obs = sorted(obs_list, key=q, reverse=True)

    actual_n_seeds = min(n_seeds, len(sorted_obs))
    candidate_seeds = sorted_obs[:actual_n_seeds]

    unique_seeds = []
    for seed in candidate_seeds:
        is_duplicate = False
        for existing in unique_seeds:
            drot, dtrans = geodesic_dist(seed['T_ij'], existing['T_ij'])
            if drot <= rot_th_deg * 0.5 and dtrans * 1000 <= trans_th_mm * 0.5:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_seeds.append(seed)

    best_score = -float('inf')
    best_inliers = []
    best_seed_idx = -1

    for seed_idx, seed in enumerate(unique_seeds):
        T0 = seed['T_ij']

        seed_inliers = []
        for o in obs_list:
            drot_deg, dmm = geodesic_dist(T0, o['T_ij'])
            if drot_deg <= rot_th_deg and dmm * 1000.0 <= trans_th_mm:
                seed_inliers.append(o)

        score = compute_consensus_score(seed_inliers, len(obs_list), q, score_mode)

        if score > best_score:
            best_score = score
            best_inliers = seed_inliers
            best_seed_idx = seed_idx

    print(f"[pairwise_consensus] Tested {len(unique_seeds)} seeds, "
          f"best seed #{best_seed_idx} with {len(best_inliers)}/{len(obs_list)} inliers "
          f"(score: {best_score:.3f})", flush=True)

    min_inliers = max(3, len(obs_list) // 5)
    if len(best_inliers) < min_inliers:
        K = min_inliers
        best_inliers = sorted_obs[:K]
        print(f"[pairwise_consensus] Multi-seed fallback: using top-{K} by quality", flush=True)

    if best_inliers:
        T_center = best_inliers[0]['T_ij']
        inlier_frames = {o['frame'] for o in best_inliers}
        for o in obs_list:
            if o['frame'] not in inlier_frames:
                drot_deg, dmm = geodesic_dist(T_center, o['T_ij'])
                if drot_deg > rot_th_deg * 2 or dmm * 1000.0 > trans_th_mm * 2:
                    print(f"[pairwise_consensus] Outlier detected - rotation: {drot_deg:.2f}° "
                          f"(threshold: {rot_th_deg}°), translation: {dmm*1000.0:.1f}mm "
                          f"(threshold: {trans_th_mm}mm)", flush=True)

    ws = []
    Ts = []
    for o in best_inliers:
        w = (min(o['n_corners'], 28) / 28.0) ** 2 / (1.0 + (o['rms_px'] / 0.5) ** 2)
        ws.append(w)
        Ts.append(o['T_ij'])

    T_avg = average_se3(Ts, ws)
    edge_weight = sum(ws) / max(len(best_inliers), 1)

    return T_avg, best_inliers, edge_weight


def se3_inv(T):
    Rm, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = Rm.T
    Ti[:3, 3] = -Rm.T @ t
    return Ti


def init_from_shortest_path(obs, cams, anchor):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(sorted(cams))

    best = {}
    for (i, j), lst in obs.items():
        if i == j:
            continue

        def q(o): return (o['rms_px'], -o['n_corners'])
        o = min(lst, key=q)
        key = tuple(sorted((i, j)))
        if (key not in best) or q(o) < q(best[key]['o']):
            best[key] = dict(i=i, j=j, o=o)

    for key, rec in best.items():
        i, j = rec["i"], rec["j"]
        o = rec["o"]
        T_ij = o["T_ij"]
        rms = o["rms_px"]
        frame = o.get("frame")
        G.add_edge(i, j, weight=float(rms), frame=frame, dir=(i, j), T_ij=T_ij)

    paths = nx.shortest_path(G, target=anchor, weight='weight')
    Ts = {anchor: np.eye(4)}
    for cam in paths.keys():
        if cam == anchor:
            continue
        path = paths[cam]
        T = np.eye(4)
        for u, v in zip(path[:-1], path[1:]):
            e = G[u][v]
            dir_uv = e.get("dir", (u, v))
            T_uv = e["T_ij"] if dir_uv == (u, v) else np.linalg.inv(e["T_ij"])
            T = T_uv @ T
        Ts[cam] = T
    return Ts


def build_pairs_canonical(obs, rot_th_deg=1.0, trans_th_mm=10.0):
    pairs = {}
    weights = {}

    for (i, j), lst in obs.items():
        if i >= j:
            continue
        T_avg, inliers, edge_w = pairwise_consensus(lst, rot_th_deg, trans_th_mm)
        if T_avg is None or len(inliers) < 3:
            continue
        pairs[(i, j)] = T_avg
        pairs[(j, i)] = np.linalg.inv(T_avg)
        weights[(i, j)] = edge_w
        weights[(j, i)] = edge_w
    return pairs, weights


def solve_pose_graph(pairs, cams, anchor,
                     edge_weights=None, rot_sigma_deg=1.0, trans_sigma_m=0.01,
                     x0_Ts=None):
    cam_list = sorted(cams)
    free = [c for c in cam_list if c != anchor]
    idx = {c: i for i, c in enumerate(free)}

    rot_scale = 1.0/np.deg2rad(rot_sigma_deg)
    trans_scale = 1.0/max(1e-9, trans_sigma_m)

    def pack(Ts):
        x = np.zeros(6*len(free))
        for c in free:
            x[6*idx[c]:6*idx[c]+6] = se3_log(Ts[c])
        return x

    def unpack(x):
        Ts = {anchor: np.eye(4)}
        for c in free:
            Ts[c] = se3_exp(x[6*idx[c]:6*idx[c]+6])
        return Ts

    if x0_Ts is not None:
        x0 = pack(x0_Ts)
    else:
        x0 = np.zeros(6*len(free))

    ew = edge_weights or {}
    if ew:
        med = np.median(list(ew.values()))
        s = med if med > 0 else 1.0
        ew = {k: max(0.1, float(v)/s) for k, v in ew.items()}

    def residuals(x):
        Ts = unpack(x)
        res = []
        for (i, j), T_ij in pairs.items():
            xi = se3_log(T_ij @ Ts[i] @ np.linalg.inv(Ts[j]))
            w = np.sqrt(ew.get((i, j), 1.0))
            res.append(w * np.hstack([rot_scale*xi[:3], trans_scale*xi[3:]]))
        return np.hstack(res) if res else np.zeros((0,))

    ls = least_squares(residuals, x0, method='trf', loss='huber', f_scale=1.0,
                       max_nfev=2000, xtol=1e-12, ftol=1e-12, gtol=1e-12, verbose=2)
    print(f"[pose-graph] success={ls.success} nfev={ls.nfev} cost={ls.cost:.3e}")
    return unpack(ls.x)
