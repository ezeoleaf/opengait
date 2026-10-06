# Pose models for open-gait

## BlazePose (default)

Needs **two** ONNX files:

1. **Detector** (`pose_detection.onnx`) — finds a person ROI (224×224)
2. **Landmarks** (`blazepose_landmark_full.onnx`) — 33 keypoints inside that ROI (256×256)

```bash
./scripts/fetch-model.sh          # or: blazepose
```

```bash
cargo run --release --features camera,onnx -- \
  --live --device 0 \
  --backend blazepose \
  --model models/blazepose_landmark_full.onnx \
  --detector models/pose_detection.onnx
```

If `--detector` is omitted, open-gait looks for `pose_detection.onnx` next to the landmark model automatically.

The detector crops a person-centered square; landmarks then track that ROI with EMA smoothing between detector refreshes. Full-frame BlazePose without a detector is jittery.

## MoveNet (Lightning)

Single full-frame model: int32 NHWC `1×192×192×3` → float `1×1×17×3` (COCO-17, remapped to BlazePose-33).

```bash
./scripts/fetch-model.sh movenet
```

```bash
cargo run --release --features camera,onnx -- \
  --live --device 0 \
  --backend movenet \
  --model models/movenet_lightning.onnx
```

Source: [Xenova/movenet-singlepose-lightning](https://huggingface.co/Xenova/movenet-singlepose-lightning).

## YOLO-Pose (YOLOv8n)

Single full-frame model: float NCHW `1×3×640×640` → `1×56×8400` (best detection’s 17 keypoints, remapped).

```bash
./scripts/fetch-model.sh yolo
```

```bash
cargo run --release --features camera,onnx -- \
  --live --device 0 \
  --backend yolo \
  --model models/yolov8n-pose.onnx
```

Source: [Xenova/yolov8-pose-onnx](https://huggingface.co/Xenova/yolov8-pose-onnx).

## All backends

```bash
./scripts/fetch-model.sh all
```
