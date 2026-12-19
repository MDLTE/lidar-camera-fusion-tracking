#!/bin/bash
# Run run_sequence over a split, sharing the sequences among parallel processes.
# With DETECTIONS=DIR, reuse the detections of an earlier run instead of YOLO.
# Usage (inside the container): tools/run_split.sh OUTPUT_DIR [tune|test|all] [jobs]
set -euo pipefail

OUTPUT="$1"; SPLIT="${2:-all}"; JOBS="${3:-3}"
ROOT="${KITTI_ROOT:-/data/kitti}"
SOURCE=(--model "${MODEL:-models/yolov8m.onnx}")
[ -n "${DETECTIONS:-}" ] && SOURCE=(--detections "$DETECTIONS")
TEST="0001 0006 0008 0010 0012 0013 0014 0015 0016 0018 0019"
TUNE="0000 0002 0003 0004 0005 0007 0009 0011 0017 0020"
case "$SPLIT" in
  test) SEQUENCES="$TEST" ;;
  tune) SEQUENCES="$TUNE" ;;
  all) SEQUENCES="$TEST $TUNE" ;;
  *) echo "Unknown split: $SPLIT" >&2; exit 1 ;;
esac

# Longest sequences first, so that the processes finish at about the same time.
for s in $SEQUENCES; do
  echo "$(find "$ROOT/training/image_02/$s" -name '*.png' | wc -l) $s"
done | sort -rn | cut -d' ' -f2 |
  xargs -P "$JOBS" -I{} install/lcf_core/bin/run_sequence \
    --root "$ROOT" "${SOURCE[@]}" --output "$OUTPUT" {} | grep frames
