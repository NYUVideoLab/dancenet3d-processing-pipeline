#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 [-n image_name] [-t tag] [-c]"
  echo "  -n image_name   Name of the Docker image (default: dance-pipeline)"
  echo "  -t tag          Tag for the Docker image (default: latest)"
  echo "  -c              Build with --no-cache"
}

IMAGE_NAME="dance-pipeline"
IMAGE_TAG="latest"
NO_CACHE=""

while getopts ":n:t:ch" opt; do
  case ${opt} in
    n)
      IMAGE_NAME="${OPTARG}"
      ;;
    t)
      IMAGE_TAG="${OPTARG}"
      ;;
    c)
      NO_CACHE="--no-cache"
      ;;
    h)
      usage
      exit 0
      ;;
    *)
      usage
      exit 1
      ;;
  esac
done
shift $((OPTIND -1))

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker not found in PATH" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_CONTEXT="${SCRIPT_DIR}"
DOCKERFILE_PATH="${SCRIPT_DIR}/Dockerfile"

USER_ID="$(id -u)"
GROUP_ID="$(id -g)"
USERNAME_ENV="${USERNAME:-dockeruser}"

export DOCKER_BUILDKIT=1

echo "Building Docker image: ${IMAGE_NAME}:${IMAGE_TAG}"
echo "  Context: ${BUILD_CONTEXT}"
echo "  Dockerfile: ${DOCKERFILE_PATH}"
echo "  UID:GID = ${USER_ID}:${GROUP_ID} (USERNAME=${USERNAME_ENV})"
[ -n "${NO_CACHE}" ] && echo "  Using --no-cache"

docker build \
  --pull ${NO_CACHE} \
  -f "${DOCKERFILE_PATH}" \
  -t "${IMAGE_NAME}:${IMAGE_TAG}" \
  --build-arg USER_ID="${USER_ID}" \
  --build-arg GROUP_ID="${GROUP_ID}" \
  --build-arg USERNAME="${USERNAME_ENV}" \
  "${BUILD_CONTEXT}"

echo "Build complete: ${IMAGE_NAME}:${IMAGE_TAG}" 