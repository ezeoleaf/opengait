#!/usr/bin/env bash
# Download pose ONNX models into models/
#
# Usage:
#   ./scripts/fetch-model.sh            # BlazePose (default)
#   ./scripts/fetch-model.sh blazepose
#   ./scripts/fetch-model.sh movenet
#   ./scripts/fetch-model.sh yolo
#   ./scripts/fetch-model.sh all
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST_DIR="$ROOT/models"
BLAZE_BASE="https://raw.githubusercontent.com/bolducmanuel/blaze_models_onnxruntime/main/pose_models"
HF="https://huggingface.co"

mkdir -p "$DEST_DIR"

fetch() {
  local dest_name="$1"
  local url="$2"
  local dest="$DEST_DIR/$dest_name"
  if [[ -f "$dest" ]]; then
    echo "Already present: $dest"
    ls -lh "$dest"
    return
  fi
  echo "Downloading $dest_name…"
  curl -fL --progress-bar -o "$dest" "$url"
  ls -lh "$dest"
}

fetch_blazepose() {
  fetch "blazepose_landmark_full.onnx" "$BLAZE_BASE/blazepose-pose_landmark_full.onnx"
  fetch "pose_detection.onnx" "$BLAZE_BASE/pose_detection.onnx"
  echo
  echo "Run BlazePose with:"
  echo "  cargo run --release --features camera,onnx -- \\"
  echo "    --live --device 0 \\"
  echo "    --backend blazepose \\"
  echo "    --model models/blazepose_landmark_full.onnx \\"
  echo "    --detector models/pose_detection.onnx"
}

fetch_movenet() {
  fetch "movenet_lightning.onnx" \
    "$HF/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx"
  echo
  echo "Run MoveNet with:"
  echo "  cargo run --release --features camera,onnx -- \\"
  echo "    --live --device 0 \\"
  echo "    --backend movenet \\"
  echo "    --model models/movenet_lightning.onnx"
}

fetch_yolo() {
  fetch "yolov8n-pose.onnx" \
    "$HF/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx"
  echo
  echo "Run YOLO-Pose with:"
  echo "  cargo run --release --features camera,onnx -- \\"
  echo "    --live --device 0 \\"
  echo "    --backend yolo \\"
  echo "    --model models/yolov8n-pose.onnx"
}

TARGET="${1:-blazepose}"
case "$TARGET" in
  blazepose|blaze|mediapipe) fetch_blazepose ;;
  movenet|move-net|mn) fetch_movenet ;;
  yolo|yolo-pose|yolov8) fetch_yolo ;;
  all)
    fetch_blazepose
    echo
    fetch_movenet
    echo
    fetch_yolo
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    echo "Use: blazepose | movenet | yolo | all" >&2
    exit 1
    ;;
esac
