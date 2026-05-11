#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import subprocess
import shutil
import numpy as np
import open3d as o3d
import time
import psutil
import gc
from pathlib import Path
from typing import Dict, List, Optional
import argparse
import yaml
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr

DEBUG = True
FAST_TMP_DIR = Path("/tmp/openmvs_processing")

OPENMVS_BIN = {
    "colmap2openmvs": "InterfaceCOLMAP",
    "densify": "DensifyPointCloud",
    "mesh": "ReconstructMesh",
    "texture": "TextureMesh"
}

RECONSTRUCTION_PARAMS = {
    "densify": {
        "resolution_level": 1,
        "min_resolution": 512,
        "max_resolution": 1024,
        "number_views": 0,
        "number_views_fuse": 2,
    }
}

DEFAULT_PARALLEL_WORKERS = 1

def _set_local_openmvs_paths():
    """Resolve OpenMVS binary paths for local (non-Docker) execution.

    Set the OPENMVS_BIN_DIR environment variable to point to the directory
    containing the OpenMVS binaries (InterfaceCOLMAP, DensifyPointCloud, etc.)
    if they are not already on your PATH.
    """
    bin_dir = os.environ.get("OPENMVS_BIN_DIR", "")
    bin_names = {
        "colmap2openmvs": "InterfaceCOLMAP",
        "densify": "DensifyPointCloud",
        "mesh": "ReconstructMesh",
        "texture": "TextureMesh",
    }
    for key, name in bin_names.items():
        if bin_dir:
            OPENMVS_BIN[key] = os.path.join(bin_dir, name)
        else:
            found = shutil.which(name)
            if found:
                OPENMVS_BIN[key] = found

def log_debug(msg: str):
    if DEBUG:
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[DEBUG {timestamp}] {msg}", flush=True)

def clear_gpu_memory():
    try:

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                log_debug("Cleared PyTorch CUDA cache")
        except ImportError:
            pass
        except Exception as e:
            log_debug(f"PyTorch CUDA cleanup failed: {e}")

        time.sleep(0.5)

        return True

    except Exception as e:
        log_debug(f"GPU memory cleanup failed: {e}")
        return False

def terminate_on_gpu_failure(reason: str):
    print("FATAL: GPU FAILURE DETECTED - TERMINATING PROGRAM", flush=True)
    print(f"Reason: {reason}", flush=True)

    # Resolve to project root: processing-scripts -> data_preprocess -> dance_code -> project_root
    parallel_runner_pid_file = Path(__file__).resolve().parents[3] / "parallel_runner.pid"
    if parallel_runner_pid_file.exists():
        try:
            pid = int(parallel_runner_pid_file.read_text().strip())
            print(f"Killing parallel_runner.sh (PID: {pid})...", flush=True)
            os.kill(pid, 9)
        except (ValueError, ProcessLookupError, PermissionError) as e:
            log_debug(f"Failed to kill parallel_runner.sh: {e}")

    try:
        subprocess.run(
            ["pkill", "-9", "-f", "parallel_runner.sh"],
            capture_output=True,
            timeout=5
        )
    except Exception:
        pass

    try:
        if Path("/.dockerenv").exists():
            print("Signaling Docker container to terminate...", flush=True)
            os.kill(1, 15)
    except Exception:
        pass

    sys.exit(1)

def run_command(cmd: List[str], cwd: Optional[Path] = None):
    cmd_str = ' '.join(str(c) for c in cmd)
    log_debug(f"Running command: {cmd_str}")

    try:
        process = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        stdout_lines = []
        for line in process.stdout:
            if DEBUG:
                print(line, end='', flush=True)
            stdout_lines.append(line)

        return_code = process.wait()

        if return_code == 0:
            return True
        else:
            log_debug(f"Command failed with return code {return_code}")
            log_debug("Last output lines:")
            for line in stdout_lines[-20:]:
                log_debug(f"  {line.rstrip()}")
            return False

    except Exception as e:
        log_debug(f"Unexpected error running command: {type(e).__name__}: {e}")
        return False

def create_openmvs_structure_in_tmp(frame_name: str, job_name: str = "") -> Path:
    FAST_TMP_DIR.mkdir(exist_ok=True)

    if job_name:
        openmvs_dir = FAST_TMP_DIR / job_name / frame_name / "openmvs"
    else:
        openmvs_dir = FAST_TMP_DIR / frame_name / "openmvs"
    openmvs_dir.mkdir(parents=True, exist_ok=True)

    (openmvs_dir / "scene").mkdir(exist_ok=True)
    (openmvs_dir / "images").mkdir(exist_ok=True)
    (openmvs_dir / "masks").mkdir(exist_ok=True)

    log_debug(f"Created fast working directory: {openmvs_dir}")
    return openmvs_dir

def convert_colmap_to_openmvs(frame_dir: Path, openmvs_dir: Path) -> tuple[bool, Path]:
    colmap_sparse_0 = frame_dir / "sparse" / "0"
    scene_file = openmvs_dir / "scene.mvs"

    if not colmap_sparse_0.exists():
        print(f"COLMAP sparse directory not found: {colmap_sparse_0}")
        return False, None

    temp_colmap = openmvs_dir / "temp_colmap"
    temp_colmap.mkdir(exist_ok=True)

    (temp_colmap / "sparse").mkdir(exist_ok=True)
    log_debug(f"Copying COLMAP sparse files from {colmap_sparse_0} to {temp_colmap / 'sparse'}")
    for file in colmap_sparse_0.iterdir():
        if file.is_file() and file.name != "points3D.ply":
            shutil.copy2(file, temp_colmap / "sparse" / file.name)

    temp_images_dir = temp_colmap / "images"
    temp_images_dir.mkdir(exist_ok=True)
    images_source_dir = frame_dir / "images"

    if images_source_dir.exists():
        image_files = list(images_source_dir.glob("*.png"))
        log_debug(f"Copying {len(image_files)} images from {images_source_dir} to {temp_images_dir}")
        for img_file in image_files:
            shutil.copy2(img_file, temp_images_dir / img_file.name)

    empty_points_file = temp_colmap / "sparse" / "points3D.txt"
    with open(empty_points_file, 'w') as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write("# Number of points: 0\n")

    cmd = [
        OPENMVS_BIN["colmap2openmvs"],
        "-i", str(temp_colmap),
        "-o", str(scene_file),
        "--image-folder", temp_images_dir,
    ]

    success = run_command(cmd, cwd=openmvs_dir)

    if success and scene_file.exists():
        print(f"Created OpenMVS scene: {scene_file}")
        return True, temp_colmap
    else:
        print(f"COLMAP to OpenMVS conversion failed")
        return False, temp_colmap

def run_dense_reconstruction(openmvs_dir: Path, reconstruction_params: Dict = None) -> bool:
    scene_file = openmvs_dir / "scene.mvs"
    if not scene_file.exists():
        print(f" Scene file not found: {scene_file}")
        return False

    cmd = [OPENMVS_BIN["densify"]]

    params = (reconstruction_params or RECONSTRUCTION_PARAMS).get("densify", {})
    for key, value in params.items():
        if isinstance(value, (int, float)):
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])
        elif value is None:
            cmd.extend([f"--{key.replace('_', '-')}"])

    cmd.extend(["-i", str(scene_file)])

    success = run_command(cmd, cwd=openmvs_dir)

    if success:
        dense_file = scene_file.with_name("scene_dense.mvs")
        if dense_file.exists():
            print(f"Dense reconstruction completed: {dense_file}")
            log_debug(f"Dense file size: {dense_file.stat().st_size / (1024**2):.1f} MB")
            return True

    print(f"Dense reconstruction failed")
    return False

def copy_results_to_base_dir(frame_dir: Path, openmvs_dir: Path) -> None:
    dense_ply = openmvs_dir / "scene_dense.ply"

    if dense_ply.exists():
        target_ply = frame_dir / "sparse" / "0" / "points3D.ply"
        shutil.copy2(dense_ply, target_ply)
        print(f"Copied dense point cloud to: {target_ply}")
        convert_ply_to_txt(target_ply)
        convert_txt_to_bin(target_ply.parent)
    else:
        print(f"Dense point cloud not found: {dense_ply}")

def convert_ply_to_txt(ply_path: Path):
    point_cloud = o3d.io.read_point_cloud(str(ply_path))
    points = np.asarray(point_cloud.points)
    num_points = int(points.shape[0])
    if point_cloud.has_colors():
        colors = (np.asarray(point_cloud.colors) * 255.0).round().astype(int)
    else:
        colors = np.zeros((num_points, 3), dtype=int)

    save_path = ply_path.with_suffix(".txt")
    with open(save_path, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {num_points}\n")
        for idx in range(num_points):
            x, y, z = points[idx]
            r, g, b = colors[idx]
            f.write(f"{idx+1} {x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} 0.000000\n")

    print(f"Converted PLY to COLMAP points3D.txt: {save_path}")

def convert_txt_to_bin(txt_dir: Path):
    cmd = [
        "colmap", "model_converter",
        "--input_path", str(txt_dir),
        "--output_path", str(txt_dir),
        "--output_type", "BIN",
    ]
    ok = run_command(cmd)
    if ok:
        print(f"Converted COLMAP TXT to BIN in: {txt_dir}")
    else:
        print(f"Failed to convert COLMAP TXT to BIN in: {txt_dir}")

def process_frame(frame_dir: Path, job_name: str = "", reconstruction_params: Dict = None) -> Dict:
    print(f"Processing frame: {frame_dir.name}" + (f" (job: {job_name})" if job_name else ""))

    gc.collect()
    clear_gpu_memory()

    start_time = time.time()
    results = {
        "frame": frame_dir.name,
        "job_name": job_name,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "success": False,
        "steps_completed": [],
        "errors": [],
        "output_files": [],
        "final_results": []
    }

    if job_name:
        tmp_frame_dir = FAST_TMP_DIR / job_name / frame_dir.name
    else:
        tmp_frame_dir = FAST_TMP_DIR / frame_dir.name

    try:
        openmvs_dir = create_openmvs_structure_in_tmp(frame_dir.name, job_name)
        results["steps_completed"].append("directory_structure")
        print(f"Using fast working directory: {openmvs_dir}")

        conversion_success, _ = convert_colmap_to_openmvs(frame_dir, openmvs_dir)
        if not conversion_success:
            results["errors"].append("COLMAP to OpenMVS conversion failed")
            return results
        results["steps_completed"].append("colmap_conversion")

        if not run_dense_reconstruction(openmvs_dir, reconstruction_params):
            results["errors"].append("Dense reconstruction failed")
            terminate_on_gpu_failure(f"Dense reconstruction failed for frame {frame_dir.name}")
        results["steps_completed"].append("dense_reconstruction")

        copy_results_to_base_dir(frame_dir, openmvs_dir)
        results["steps_completed"].append("copy_results")

        results["success"] = True
        results["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        results["processing_time"] = time.time() - start_time

        print(f"Processing time: {results['processing_time']:.1f} seconds")
        print(f"Final results available in: {frame_dir}")

    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        results["errors"].append(error_msg)
        print(f"  {error_msg}")
        terminate_on_gpu_failure(f"Unexpected error in frame {frame_dir.name}: {e}")
    finally:
        if tmp_frame_dir.exists():
            try:
                shutil.rmtree(tmp_frame_dir)
                log_debug(f"Cleaned up tmp directory: {tmp_frame_dir}")
            except Exception as cleanup_error:
                log_debug(f"Failed to clean up {tmp_frame_dir}: {cleanup_error}")

        gc.collect()

    return results

def check_frame_has_pointcloud(frame_dir: Path) -> bool:
    pointcloud_file = frame_dir / "sparse" / "0" / "points3D.ply"

    if pointcloud_file.exists():
        file_size = pointcloud_file.stat().st_size
        if file_size > 1000:
            openmvs_dir = frame_dir / "openmvs"
            if openmvs_dir.exists():
                print(f"    Warning: {frame_dir.name} has openmvs/ dir - likely interrupted, will reprocess")
                return False

            return True

    return False


def process_frame_worker(args_tuple) -> Dict:
    frame_dir_str, _, config_path, is_docker, job_name = args_tuple
    frame_dir = Path(frame_dir_str)

    stdout_capture = StringIO()
    stderr_capture = StringIO()

    with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
        if not is_docker:
            _set_local_openmvs_paths()

        reconstruction_params = None
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    cfg = yaml.safe_load(f) or {}
                openmvs_node = cfg.get("openmvs")
                if isinstance(openmvs_node, dict) and isinstance(openmvs_node.get("reconstruction_params"), dict):
                    reconstruction_params = openmvs_node["reconstruction_params"]
            except Exception:
                pass

        result = process_frame(frame_dir, job_name, reconstruction_params)

    captured_output = stdout_capture.getvalue()
    captured_stderr = stderr_capture.getvalue()
    if captured_stderr:
        captured_output += "\n[stderr]\n" + captured_stderr

    result["output"] = captured_output
    return result


def main():
    global RECONSTRUCTION_PARAMS

    parser = argparse.ArgumentParser(description="OpenMVS Dense Reconstruction Pipeline")
    parser.add_argument("--input", "-i", type=str, required=True,
                       help="Input directory containing frame data")
    parser.add_argument("--frame", "-f", type=str, default=None,
                       help="Process only specific frame (e.g., 0000001)")
    parser.add_argument("--config", type=str, default=None,
                       help="Path to pipeline YAML config to read OpenMVS overrides")
    parser.add_argument("--docker", action="store_true", default=False,
                       help="Whether to run in Docker container")
    parser.add_argument("--start_frame", type=int, default=None,
                       help="Start processing from this frame ID (inclusive)")
    parser.add_argument("--end_frame", type=int, default=None,
                       help="Stop processing at this frame ID (inclusive)")
    parser.add_argument("--skip_existing", action="store_true", default=False,
                       help="Skip frames that already have point clouds generated")
    parser.add_argument("--parallel_workers", "-p", type=int, default=None,
                       help="Number of parallel workers for processing frames")
    parser.add_argument("--job_name", "-j", type=str, default=None,
                       help="Job/sequence name for parallel processing")

    args = parser.parse_args()
    openmvs_start_time = time.time()

    num_workers = DEFAULT_PARALLEL_WORKERS

    if not args.docker:
        _set_local_openmvs_paths()

    if args.config and os.path.exists(args.config):
        try:
            with open(args.config, "r") as f:
                cfg = yaml.safe_load(f) or {}
            openmvs_node = cfg.get("openmvs")
            if isinstance(openmvs_node, dict):
                if isinstance(openmvs_node.get("reconstruction_params"), dict):
                    RECONSTRUCTION_PARAMS = openmvs_node["reconstruction_params"]
                    print("Using OpenMVS reconstruction params from config (replacing defaults).")
                if args.parallel_workers is None and "parallel_workers" in openmvs_node:
                    num_workers = int(openmvs_node["parallel_workers"])
        except Exception as e:
            print(f"Warning: Failed to read OpenMVS overrides from {args.config}: {e}")

    if args.parallel_workers is not None:
        num_workers = args.parallel_workers

    num_workers = max(1, num_workers)

    input_dir = Path(args.input)

    if args.job_name:
        job_name = args.job_name.lower()
    else:
        path_parts = input_dir.parts
        job_name = ""
        for i, part in enumerate(path_parts):
            if part in ("images_and_masks",) and i > 0:
                job_name = path_parts[i - 1].lower()
                break
        if not job_name:
            job_name = input_dir.parent.name.lower() if input_dir.parent.name else "default"

    print("OPENMVS DENSE RECONSTRUCTION PIPELINE")
    print(f"Input/Output directory: {input_dir}")
    print(f"Job name: {job_name}")
    print(f"Temp directory: {FAST_TMP_DIR / job_name}")
    print(f"Parallel workers: {num_workers}")
    print(f"Results will be placed directly in each frame directory")
    print()

    if not input_dir.exists():
        print(f"Error: Input directory {input_dir} does not exist!")
        sys.exit(1)

    if args.frame:
        frame_dirs = [input_dir / args.frame]
        if not frame_dirs[0].exists():
            print(f"Error: Frame directory {args.frame} not found!")
            sys.exit(1)
    else:
        frame_dirs = []
        for item in sorted(input_dir.iterdir()):
            if item.is_dir() and item.name.isdigit():
                frame_dirs.append(item)

    if not frame_dirs:
        sys.exit(1)

    print(f"Found {len(frame_dirs)} frame(s) to process")

    if args.start_frame is not None or args.end_frame is not None:
        original_count = len(frame_dirs)
        filtered_dirs = []

        for frame_dir in frame_dirs:
            frame_id = int(frame_dir.name)

            if args.start_frame is not None and frame_id < args.start_frame:
                continue
            if args.end_frame is not None and frame_id > args.end_frame:
                continue

            filtered_dirs.append(frame_dir)

        frame_dirs = filtered_dirs

        if args.start_frame is not None:
            print(f"Filtering: start_frame={args.start_frame}")
        if args.end_frame is not None:
            print(f"Filtering: end_frame={args.end_frame}")
        print(f"After filtering: {len(frame_dirs)} frame(s) to process (was {original_count})")

    if args.skip_existing:
        original_count = len(frame_dirs)
        filtered_dirs = []
        filtered_frames = []
        skipped_frames = []

        for frame_dir in frame_dirs:
            if check_frame_has_pointcloud(frame_dir):
                skipped_frames.append(frame_dir.name)
            else:
                filtered_dirs.append(frame_dir)
                filtered_frames.append(frame_dir.name)

        frame_dirs = filtered_dirs

        if skipped_frames:
            print(f"\nSkipped {len(skipped_frames)} frame(s) with existing point clouds")

        print(f"\nFrames to process after skipping existing:", flush=True)
        for i in range(0, len(filtered_frames), 15):
            print(f"  {', '.join(filtered_frames[i:i+15])}")

        print(f"After filtering existing: {len(frame_dirs)} frame(s) to process (was {original_count})")

    if len(frame_dirs) == 0:
        print("No frames to process after filtering. Exiting.")
        sys.exit(0)

    print(f"Will process {len(frame_dirs)} frame(s): {frame_dirs[0].name} to {frame_dirs[-1].name}")
    print()

    if args.frame:
        print(f"Processing single frame in subprocess (job: {job_name})")
        frame_results = process_frame(frame_dirs[0], job_name, RECONSTRUCTION_PARAMS)
        if frame_results["success"]:
            print(f"Frame {args.frame} completed successfully in subprocess")
            sys.exit(0)
        else:
            print(f"Frame {args.frame} failed in subprocess")
            sys.exit(1)

    successful_frames = 0
    failed_frames = []

    if num_workers == 1:
        print("Processing frames sequentially...")
        for idx, frame_dir in enumerate(frame_dirs):
            print(f"\nLaunching subprocess for frame: {frame_dir.name} ({idx+1}/{len(frame_dirs)})")

            cmd = [
                sys.executable,
                __file__,
                "--input", str(input_dir),
                "--frame", frame_dir.name,
                "--job_name", job_name,
            ]

            if args.docker:
                cmd.append("--docker")

            if args.config:
                cmd.extend(["--config", args.config])

            try:
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1
                )

                frame_timeout = 600
                start_time = time.time()

                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)

                        if time.time() - start_time > frame_timeout:
                            print(f"\nFrame {frame_dir.name} timeout - sending SIGTERM...", flush=True)
                            process.terminate()
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                print(f"Graceful termination failed - force killing...", flush=True)
                                process.kill()
                                process.wait()
                            terminate_on_gpu_failure(f"Frame {frame_dir.name} timed out after {frame_timeout}s (likely GPU hang)")

                    return_code = process.wait(timeout=30)
                except TimeoutError:
                    return_code = -1

                if return_code == 0:
                    successful_frames += 1
                else:
                    print(f"Frame {frame_dir.name} failed with return code {return_code}")
                    terminate_on_gpu_failure(f"Subprocess failed for frame {frame_dir.name} with return code {return_code}")

            except Exception as e:
                print(f"Unexpected error processing frame {frame_dir.name}: {e}")
                try:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)
                except (ProcessLookupError, subprocess.TimeoutExpired, OSError):
                    pass
                terminate_on_gpu_failure(f"Unexpected error processing frame {frame_dir.name}: {e}")
    else:
        print(f"Processing frames in parallel with {num_workers} workers...")
        print("(Output from each frame will be printed together when it completes)\n")

        worker_args = [
            (str(frame_dir), str(input_dir), args.config, args.docker, job_name)
            for frame_dir in frame_dirs
        ]

        mp_context = multiprocessing.get_context("spawn")

        with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp_context) as executor:
            future_to_frame = {
                executor.submit(process_frame_worker, arg): arg[0]
                for arg in worker_args
            }

            completed_count = 0

            for future in as_completed(future_to_frame):
                frame_path = future_to_frame[future]
                frame_name = Path(frame_path).name
                completed_count += 1

                try:
                    result = future.result(timeout=600)

                    if result.get("output"):
                        print(result["output"], end="", flush=True)

                    if result["success"]:
                        successful_frames += 1
                        print(f"[{completed_count}/{len(frame_dirs)}] Frame {frame_name} completed successfully "
                              f"in {result.get('processing_time', 0):.1f}s\n", flush=True)
                    else:
                        print(f"[{completed_count}/{len(frame_dirs)}] Frame {frame_name} FAILED: "
                              f"{result.get('errors', ['Unknown error'])}\n", flush=True)
                        terminate_on_gpu_failure(f"Parallel worker failed for frame {frame_name}: {result.get('errors', ['Unknown error'])}")
                except TimeoutError:
                    print(f"[{completed_count}/{len(frame_dirs)}] Frame {frame_name} TIMED OUT\n", flush=True)
                    terminate_on_gpu_failure(f"Parallel worker timed out for frame {frame_name}")
                except Exception as e:
                    print(f"[{completed_count}/{len(frame_dirs)}] Frame {frame_name} EXCEPTION: {e}\n", flush=True)
                    terminate_on_gpu_failure(f"Parallel worker exception for frame {frame_name}: {e}")

    openmvs_end_time = time.time()
    total_time = openmvs_end_time - openmvs_start_time

    print("PROCESSING COMPLETE")
    print(f"Total frames: {len(frame_dirs)}")
    print(f"Successful: {successful_frames}")
    print(f"Failed: {len(failed_frames)}")
    if failed_frames:
        print(f"Failed frames: {', '.join(failed_frames[:20])}")
        if len(failed_frames) > 20:
            print(f"  ... and {len(failed_frames) - 20} more")
    print(f"\nParallel workers used: {num_workers}")
    print(f"OpenMVS processing completed in {total_time/3600:.2f} hours")
    print(f"Results are available in each frame directory")

if __name__ == "__main__":
    main()
