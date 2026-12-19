#!/bin/bash
# Download COCO-pretrained YOLO weights and export them to ONNX in models/.
# Usage: tools/export_yolo.sh [model] [height] [width]
set -euo pipefail

MODEL="${1:-yolov8m}"
# KITTI images are about 375x1242, so a wide input wastes almost no padding.
HEIGHT="${2:-384}"
WIDTH="${3:-1248}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "${ROOT}/models"
docker build -t lidar-camera-fusion:export - < "${ROOT}/docker/export.Dockerfile"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "${ROOT}/models:/models" \
  lidar-camera-fusion:export \
  yolo export "model=${MODEL}.pt" format=onnx "imgsz=[${HEIGHT},${WIDTH}]" opset=17 simplify=True
ls -lh "${ROOT}/models/${MODEL}.onnx"
