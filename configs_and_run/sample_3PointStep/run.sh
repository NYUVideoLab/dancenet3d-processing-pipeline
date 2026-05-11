#!/bin/bash

USER_ID=$(id -u)
GROUP_ID=$(id -g)
# phase options:
# all - run all phase(calibration, image process for generating masks images and depth maps, openmvs for point cloud generation)
# calibration - run only calibration phase
# image_process - run only image process phase (need to run calibration first)
# image_process_with_openmvs - run only image process phase and openmvs for point cloud generation (need to run calibration first)
# openmvs - run only openmvs for point cloud generation (need to run image process first)
PHASE='openmvs'

# ===== SET YOUR PATHS HERE =====
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# raw input data path
INPUT_DATA_PATH="/path/to/your/raw/sequence/data"
# existing calibration path (only needed if PHASE != calibration)
EXISTING_CALIBRATIONS_PATH="/path/to/your/calibration/poses"
# raw calibration data sequence 1 (only needed if PHASE == calibration or all)
RAW_CALIBRATIONS_PATH_1="/path/to/your/raw/calibration/take1"
# raw calibration data sequence 2 (only needed if PHASE == calibration or all)
RAW_CALIBRATIONS_PATH_2="/path/to/your/raw/calibration/take2"
# output data path
OUTPUT_DATA_PATH="/path/to/your/output"

# config file path (relative to this script by default)
CONFIG_FILE="${SCRIPT_DIR}/config-3pointstep.yaml"

DOCKER_NAME="3pointstep"
LOG_DIR="${SCRIPT_DIR}/../../terminal_output"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/3PointStep.log"
echo "Output will be logged to: $LOG_FILE"

{
echo "Dance Motion Capture Processing Pipeline"
echo "========================================"
echo "Phase: $PHASE"
echo "Input data path: $INPUT_DATA_PATH"
if [ "$PHASE" == "calibration" ]; then
    echo "Raw calibration data sequence 1: $RAW_CALIBRATIONS_PATH_1"
    echo "Raw calibration data sequence 2: $RAW_CALIBRATIONS_PATH_2"
else
    echo "Input data path: $INPUT_DATA_PATH"
fi
echo "Output data path: $OUTPUT_DATA_PATH"
echo "Config file: $CONFIG_FILE"
echo "========================================"

# Validate paths before running Docker
echo "Validating paths..."

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE"
    exit 1
fi

# Check if input data exists (skip for calibration-only phase)
if [ "$PHASE" != "calibration" ] && [ ! -d "$INPUT_DATA_PATH" ]; then
    echo "ERROR: Input data path not found: $INPUT_DATA_PATH"
    exit 1
fi

# Check calibration paths for calibration or all phase
if [ "$PHASE" == "calibration" ] || [ "$PHASE" == "all" ]; then
    if [ ! -d "$RAW_CALIBRATIONS_PATH_1" ]; then
        echo "ERROR: Calibration path 1 not found: $RAW_CALIBRATIONS_PATH_1"
        exit 1
    fi
    if [ ! -d "$RAW_CALIBRATIONS_PATH_2" ]; then
        echo "ERROR: Calibration path 2 not found: $RAW_CALIBRATIONS_PATH_2"
        exit 1
    fi
fi

# Check existing calibration for non-calibration phases
if [ "$PHASE" != "calibration" ] && [ "$PHASE" != "all" ] && [ ! -d "$EXISTING_CALIBRATIONS_PATH" ]; then
    echo "ERROR: Existing calibration path not found: $EXISTING_CALIBRATIONS_PATH"
    exit 1
fi

echo "All paths validated successfully!"

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DATA_PATH"

echo "Starting Docker container..."
echo ""

docker rm -f $DOCKER_NAME 2>/dev/null || true

# Run the complete pipeline with GPU support
# !!!mounted directories name have to match the config file!!!
docker run --rm --gpus all \
    --name $DOCKER_NAME \
    --dns 1.1.1.1 --dns 8.8.8.8 \
    -v "$INPUT_DATA_PATH:/data/input" \
    -v "$EXISTING_CALIBRATIONS_PATH:/data/existing_calibrations" \
    -v "$OUTPUT_DATA_PATH:/data/output" \
    -v "$CONFIG_FILE:/config.yaml" \
    -v "$RAW_CALIBRATIONS_PATH_1:/data/raw_calibration_1" \
    -v "$RAW_CALIBRATIONS_PATH_2:/data/raw_calibration_2" \
    -v "${SCRIPT_DIR}/../../models:/data/models" \
    dance-pipeline:latest \
    --phase $PHASE \

DOCKER_EXIT_CODE=$?

echo ""
if [ $DOCKER_EXIT_CODE -ne 0 ]; then
    echo "ERROR: Docker container failed with exit code $DOCKER_EXIT_CODE"
    echo "Check the log for details."
else
    echo "Pipeline execution completed!"
fi
echo "Check the output in: $OUTPUT_DATA_PATH"
exit $DOCKER_EXIT_CODE
} &> "$LOG_FILE"
