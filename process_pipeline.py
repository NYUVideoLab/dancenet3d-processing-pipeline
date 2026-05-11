#!/usr/bin/env python3

import os
import sys
import argparse
import yaml
import subprocess
from pathlib import Path
import json
import shutil
import time

class DanceProcessingPipeline:
    CUDA_ERROR_EXIT_CODE = 77

    def __init__(self, config_file, phase, docker_mode=False):
        self.config_file = config_file
        self.config = self.load_config(config_file)
        self.pose_path = None
        self.phase = phase
        self.docker_mode = docker_mode

        self.validate()
        self.setup_pose_path()

        self.copy_config_to_output_base_path(config_file)
        if self.docker_mode:
            dataset_prep_dir = "/workspace/dance_code/data_preprocess/dataset-prep"
        else:
            dataset_prep_dir = str(Path(__file__).resolve().parent / "dance_code" / "data_preprocess" / "dataset-prep")
        self.dataset_prep_dir = dataset_prep_dir

    def _requires_existing_calibration(self):
        return self.phase in ('image_process', 'image_process_with_openmvs', 'openmvs')

    def load_config(self, config_file):
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)

    def copy_config_to_output_base_path(self, config_file):
        shutil.copy(config_file, os.path.join(self.config['output_base_path'], os.path.basename(config_file)))

    def validate(self):
        self.validate_config()
        self.validate_path()

    def validate_config(self):
        required_keys = ['raw_data_path', 'output_base_path']
        if self.phase in ('image_process', 'image_process_with_openmvs', 'all'):
            required_keys.append('images_and_masks')

        if self._requires_existing_calibration():
            required_keys.append('existing_calibration_path')
        else:
            required_keys.extend(['calibration_sequences', 'calibration_merge_root', 'calibration'])

        if self.phase in ('image_process_with_openmvs', 'openmvs', 'all'):
            required_keys.append('openmvs')

        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required configuration key: {key}")

    def validate_path(self):
        if self._requires_existing_calibration():
            if not os.path.exists(self.config['existing_calibration_path']):
                raise ValueError(f"Existing calibration path not found: {self.config['existing_calibration_path']}")
            if len(list(Path(self.config['existing_calibration_path']).glob('*.json'))) == 0:
                raise ValueError(f"No calibration poses found in existing calibration path: {self.config['existing_calibration_path']}")
        else:
            if not os.path.exists(self.config['calibration_sequences'][0]['path']):
                raise ValueError(f"Raw calibration data sequence 1 not found: {self.config['calibration_sequences'][0]['path']}")
            if not os.path.exists(self.config['calibration_sequences'][1]['path']):
                raise ValueError(f"Raw calibration data sequence 2 not found: {self.config['calibration_sequences'][1]['path']}")

        if not os.path.exists(self.config['raw_data_path']):
            raise ValueError(f"Raw data path not found: {self.config['raw_data_path']}")
        if not os.path.exists(self.config['output_base_path']):
            os.makedirs(self.config['output_base_path'], exist_ok=True)

    def setup_pose_path(self):
        if self._requires_existing_calibration():
            existing_path = self.config['existing_calibration_path']
            self.pose_path = existing_path
            print(f"Using existing calibration poses at: {self.pose_path}")

    def run_calibration_pipeline(self):
        print("PHASE 1: CAMERA CALIBRATION")

        calibration_results = []

        for seq_config in self.config['calibration_sequences']:
            seq_name = seq_config['name']
            seq_path = seq_config['path']
            output_dir = os.path.join(self.config['output_base_path'], 'calibration', seq_name)

            print(f"\nProcessing calibration sequence: {seq_name}")

            cmd = [
                "python", "calibrate_and_save.py",
                "--task", "match",
                "--root_path", seq_path,
                "--output_dir", output_dir,
                "--corner_threshold", str(self.config['calibration']['corner_threshold']),
                "--rms_threshold", str(self.config['calibration']['rms_threshold']),
            ]

            success = self.run_command(cmd, f"Calibration matching for {seq_name}", cwd=self.dataset_prep_dir)
            if success:
                result_file = os.path.join(output_dir, 'result.pkl')
                calibration_results.append(result_file)
            else:
                raise RuntimeError(f"Calibration failed for sequence {seq_name}")

        merge_output_dir = os.path.join(self.config['output_base_path'], 'calibration', 'merged')

        cmd = [
            "python", "calibrate_and_save.py",
            "--task", "merge",
            "--root_path", self.config['calibration_merge_root'],
            "--output_dir", merge_output_dir,
            "--result_dict"
        ] + calibration_results

        success = self.run_command(cmd, "Merging calibration results", cwd=self.dataset_prep_dir)
        if not success:
            raise RuntimeError("Calibration merge failed")

        self.pose_path = os.path.join(merge_output_dir, 'poses')
        print(f"\nCalibration completed. Poses saved to: {self.pose_path}")

    def run_command(self, cmd, description="", cwd=None):
        print(f"\nEXECUTING: {description}")
        print(f"Command: {' '.join(cmd)}")
        if cwd:
            print(f"Working directory: {cwd}")

        try:
            subprocess.run(cmd, check=True, text=True, cwd=cwd)
            print(f"{description} completed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error in {description}")
            print(f"Return code: {e.returncode}")
            if e.stdout:
                print(f"Stdout: {e.stdout}")
            if e.stderr:
                print(f"Stderr: {e.stderr}")

            if e.returncode == self.CUDA_ERROR_EXIT_CODE:
                print(f"FATAL: CUDA error detected in subprocess - propagating exit code {self.CUDA_ERROR_EXIT_CODE}")
                sys.exit(self.CUDA_ERROR_EXIT_CODE)

            return False

    def process_images_and_masks(self):
        print("PHASE 1: GENERATING IMAGES AND MASKS")

        if not self.pose_path:
            raise RuntimeError("Pose path not set")

        cmd = ["python", "../processing-scripts/01_images_and_masks_whole_sequence.py",
               "--root_path", self.config["raw_data_path"],
               "--pose_path", self.pose_path,
               "--save_path", os.path.join(self.config["output_base_path"], "images_and_masks")]

        if self.config.get('images_and_masks', {}).get('start_frame') is not None:
            cmd.extend(["--start_frame", str(self.config['images_and_masks']['start_frame'])])
        if self.config.get('images_and_masks', {}).get('end_frame') is not None:
            cmd.extend(["--end_frame", str(self.config['images_and_masks']['end_frame'])])

        sam3_config = self.config.get('images_and_masks', {}).get('sam3', {})

        if sam3_config.get('prompts'):
            cmd.extend(["--sam3_prompts", json.dumps(sam3_config['prompts'])])

        if sam3_config.get('bg_prompts'):
            cmd.extend(["--sam3_bg_prompts", json.dumps(sam3_config['bg_prompts'])])

        if sam3_config.get('bg_subtract_threshold') is not None:
            cmd.extend(["--sam3_bg_subtract_threshold", str(sam3_config['bg_subtract_threshold'])])
        if sam3_config.get('min_fallback_score') is not None:
            cmd.extend(["--sam3_min_fallback_score", str(sam3_config['min_fallback_score'])])
        if sam3_config.get('min_component_ratio') is not None:
            cmd.extend(["--sam3_min_component_ratio", str(sam3_config['min_component_ratio'])])
        if sam3_config.get('morph_close_size') is not None:
            cmd.extend(["--sam3_morph_close_size", str(sam3_config['morph_close_size'])])

        images_masks_config = self.config.get('images_and_masks', {})
        if images_masks_config.get('video_mode', False):
            cmd.append("--video_mode")
        if images_masks_config.get('video_prompt_frame') is not None:
            cmd.extend(["--video_prompt_frame", str(images_masks_config['video_prompt_frame'])])

        if images_masks_config.get('skip_image_conversion', False):
            cmd.append("--skip_image_conversion")

        if images_masks_config.get('no_overlays', False):
            cmd.append("--no_overlays")

        if images_masks_config.get('single_camera') is not None:
            cmd.extend(["--single_camera", str(images_masks_config['single_camera'])])

        success = self.run_command(cmd, "Generating images and masks for all frames", cwd=self.dataset_prep_dir)
        if not success:
            raise RuntimeError("Images and masks generation failed")

    def process_convert_colmap(self):
        print("PHASE 2: COLMAP DATA")

        cmd = [
            "python", "../processing-scripts/02_colmap_without_pcd.py",
            "--root_path", os.path.join(self.config["output_base_path"], "images_and_masks"),
            "--pose_path", self.pose_path
        ]

        success = self.run_command(cmd, "Generating COLMAP data for all frames", cwd=self.dataset_prep_dir)
        if not success:
            raise RuntimeError("COLMAP generation failed")

    def process_openmvs(self):
        print("PHASE 3: OPENMVS")

        cmd = [
            "python", "../processing-scripts/03_openmvs_generate_pcd.py",
            "--input", os.path.join(self.config["output_base_path"], "images_and_masks"),
            "--config", self.config_file,
        ]
        if self.docker_mode:
            cmd.append("--docker")

        if self.config.get('openmvs', {}).get('start_frame') is not None:
            cmd.extend(["--start_frame", str(self.config['openmvs']['start_frame'])])
        if self.config.get('openmvs', {}).get('end_frame') is not None:
            cmd.extend(["--end_frame", str(self.config['openmvs']['end_frame'])])

        if self.config.get('openmvs', {}).get('skip_existing', False):
            cmd.append("--skip_existing")
            print("OpenMVS will skip frames that already have point clouds")

        success = self.run_command(cmd, "Running OpenMVS", cwd=self.dataset_prep_dir)
        if not success:
            raise RuntimeError("OpenMVS failed")

    def run_image_process_pipeline(self):
        print("IMAGE PROCESSING PIPELINE: Images & Masks -> COLMAP")

        try:
            self.process_images_and_masks()
            self.process_convert_colmap()
            print("IMAGE PROCESSING PIPELINE COMPLETED!")
        except Exception:
            print("IMAGE PROCESSING PIPELINE FAILED")
            raise

    def run_image_process_with_openmvs_pipeline(self):
        print("IMAGE PROCESSING WITH OPENMVS PIPELINE: Images & Masks -> COLMAP -> OpenMVS")

        try:
            self.process_images_and_masks()
            self.process_convert_colmap()
            self.process_openmvs()
            print("IMAGE PROCESSING WITH OPENMVS PIPELINE COMPLETED!")
        except Exception:
            print("IMAGE PROCESSING WITH OPENMVS PIPELINE FAILED")
            raise

    def run_all_pipeline(self):
        print("DANCE MOTION CAPTURE PROCESSING PIPELINE")
        print(f"Configuration loaded from: {self.config_file}")
        print(f"Output directory: {self.config['output_base_path']}")

        try:
            self.run_calibration_pipeline()
            self.run_image_process_with_openmvs_pipeline()
        except Exception as e:
            print("PIPELINE FAILED")
            print(f"Error: {e}")
            sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Dance Motion Capture Processing Pipeline")
    parser.add_argument("--config", required=True, help="Path to configuration YAML file")
    parser.add_argument("--phase", choices=['all', 'calibration', 'image_process', 'image_process_with_openmvs', 'openmvs'],
                       default='all', help="Which phase to run")
    parser.add_argument("--docker", action="store_true", default=False,
                       help="Whether to run in Docker container")

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Configuration file {args.config} not found")
        sys.exit(1)

    process_start_time = time.time()
    print(f"Starting initialization at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    pipeline = DanceProcessingPipeline(args.config, args.phase, docker_mode=args.docker)
    print(f"Initialization completed at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    if args.phase == 'all':
        pipeline.run_all_pipeline()
    elif args.phase == 'calibration':
        pipeline.run_calibration_pipeline()
    elif args.phase == 'image_process':
        pipeline.run_image_process_pipeline()
    elif args.phase == 'image_process_with_openmvs':
        pipeline.run_image_process_with_openmvs_pipeline()
    elif args.phase == 'openmvs':
        pipeline.process_openmvs()

    process_end_time = time.time()
    total_process_time = process_end_time - process_start_time
    print(f"\nTotal processing completed in {total_process_time/3600:.2f} hours")

if __name__ == "__main__":
    main()
