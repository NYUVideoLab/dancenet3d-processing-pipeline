# DanceNet3D Processing Pipeline

Multi-camera dance motion capture processing pipeline. Handles camera calibration, image/mask generation, depth estimation, and point cloud reconstruction from synchronized multi-view camera data.

This is the processing code behind the [DanceNet3D dataset](https://huggingface.co/datasets/nyuvideolab/danceNet3D).

Our paper is published at 3DMV @ CVPR [link](https://openaccess.thecvf.com/content/CVPR2026W/3DMV/papers/Wei_DanceNet3D_A_3D_Dance_Dataset_with_Multi-View_Videos_and_3DGS_CVPRW_2026_paper.pdf).

## Requirements

- NVIDIA GPU with CUDA support
- Docker with GPU support (recommended), or:
  - Python 3.12, PyTorch 2.7+, COLMAP, OpenMVS
  - See `environment.yml` for full conda environment

## Quick Start (Docker)

### 1. Build the Docker image

```bash
./build_docker.sh
```

### 2. Configure your sequence

Copy the sample config and update paths:

```bash
cp -r configs_and_run/sample_3PointStep configs_and_run/my_sequence
```

Edit `configs_and_run/my_sequence/run.sh` and set the paths at the top:
- `INPUT_DATA_PATH` - path to raw camera data
- `EXISTING_CALIBRATIONS_PATH` - path to calibration poses (if reusing calibration)
- `OUTPUT_DATA_PATH` - where to write output

Edit the YAML config to match your Docker volume mount points.

### 3. Run

```bash
cd configs_and_run/my_sequence
./run.sh
```

## Quick Start (Local)

```bash
# Set up conda environment
conda env create -f environment.yml
conda activate dance

# Run the pipeline
python process_pipeline.py \
    --config configs_and_run/sample_3PointStep/config-3pointstep.yaml \
    --phase image_process_with_openmvs
```

> **Note**: The sample config uses Docker container paths (`/data/input`, `/data/output`, etc.). When running locally, update the YAML paths to point to your actual filesystem locations.

## Pipeline Phases

| Phase | Description |
|-------|-------------|
| `calibration` | Multi-camera calibration using ChArUco boards |
| `image_process` | Generate undistorted images, masks (SAM3), and COLMAP data |
| `image_process_with_openmvs` | Image processing + OpenMVS dense point clouds |
| `openmvs` | Point cloud generation only (requires existing COLMAP data) |
| `all` | Full pipeline: calibration + image processing + OpenMVS |

## Project Structure

```
.
├── process_pipeline.py                 # Main orchestrator
├── Dockerfile                          # Multi-stage Docker build
├── build_docker.sh                     # Docker build helper
├── environment.yml                     # Conda environment
├── configs_and_run/                    # Per-sequence configs
│   └── sample_3PointStep/
│       ├── config-3pointstep.yaml      # Pipeline config
│       └── run.sh                      # Docker launch script
└── dance_code/data_preprocess/
    ├── processing-scripts/
    │   ├── 01_images_and_masks_whole_sequence.py
    │   ├── 02_colmap_without_pcd.py
    │   └── 03_openmvs_generate_pcd.py
    └── dataset-prep/
        ├── calibrate_and_save.py       # Camera calibration
        ├── macbeth_color_calibrate.py   # Color LUT generation
        ├── utils/                      # Shared utilities
        │   ├── structure_v2.py         # Core data structures
        │   ├── camera_utils.py         # Camera transforms
        │   ├── prepare_data.py         # Data loading (YUV422, metadata)
        │   ├── depth_utils.py          # Depth processing
        │   ├── calibration_utils.py    # ChArUco detection
        │   └── color_calibration.py    # Color correction
        └── submodule/sam3/             # SAM3 for mask generation
```

## Configuration

YAML configs control all pipeline parameters. Key fields:

```yaml
# Data paths (must match Docker volume mounts if using Docker)
raw_data_path: "/data/input"
output_base_path: "/data/output"
existing_calibration_path: "/data/existing_calibrations"

# Frame range (optional)
images_and_masks:
  start_frame: 0
  end_frame: 1000

# OpenMVS reconstruction settings
openmvs:
  start_frame: 0
  end_frame: 1000
  reconstruction_params:
    densify:
      resolution_level: 1
      min_resolution: 1280
      max_resolution: 1280
      number_views_fuse: 3
```

## Data Format

**Input**: Synchronized multi-camera captures in YUV422 raw format with JSON metadata per camera.

**Output per frame**:
- `images/` - Undistorted, rotated, color-corrected PNG images
- `masks/` - Binary foreground masks (SAM3)
- `sparse/0/` - COLMAP camera calibration + dense point cloud

## Color Calibration (Optional)

Generate per-camera color correction LUTs from Macbeth ColorChecker captures:

```bash
python dance_code/data_preprocess/dataset-prep/macbeth_color_calibrate.py \
    --input_dirs /path/to/color_calibration_take1 /path/to/color_calibration_take2 \
    --output_dir dance_code/data_preprocess/dataset-prep/color_lut \
    --visualize
```

Place the generated `.cube` files in `color_lut/` and they will be automatically applied during image processing.

## Notes

- **SAM3 model weights** (`sam3.pt`, ~3.3GB) are not included. Place them at `dance_code/data_preprocess/dataset-prep/submodule/sam3/sam3.pt`.
- **OpenMVS binaries** (non-Docker): Set the `OPENMVS_BIN_DIR` environment variable or ensure `InterfaceCOLMAP` and `DensifyPointCloud` are on your PATH.
- All images are rotated 90 degrees clockwise to portrait orientation after undistortion.

## Citation

```bibtex
@inproceedings{wei2026dancenet3d,
  title     = {DanceNet3D: A 3D Dance Dataset with Multi-View Videos and 3DGS Reconstructions},
  author    = {Wei, Shihang and Li, Mingjian and Gong, Ran and Hu, Yueyu and Wang, Yao},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  year      = {2026},
  note      = {Equal contribution: Shihang Wei and Mingjian Li}
}
``` 

## Authors

NYU Video Lab
