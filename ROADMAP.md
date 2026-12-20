# Roadmap — open-gait (Rust)

Real-time running gait analysis: camera → BlazePose ONNX → biomechanics → JSON / WebSocket.

## Done

- [x] Cargo binary with modular layout (`camera`, `pose`, `biomechanics`, `main`)
- [x] Synthetic camera + synthetic pose for offline demos / CI
- [x] Live capture via `nokhwa` (`--features camera -- --live`)
- [x] BlazePose landmark ONNX inference (`--features onnx --model …`)
- [x] Person detector ROI + EMA tracking (`pose_detection.onnx`)
- [x] Oriented / rotated ROI (MediaPipe affine warp)
- [x] Throttled JPEG preview frames over WebSocket
- [x] Side-view calibration (`--facing`, `--height-cm` → overstride cm)
- [x] Landmark coord auto-detect (normalized vs 256-pixel space)
- [x] MediaPipe-style `[-1, 1]` preprocessing for detector / landmarks
- [x] Biomechanics: knee flexion, torso lean, overstride, cadence (SPM)
- [x] Front / back (frontal-plane) metrics: hip drop, lateral lean, knee valgus, crossover
- [x] Runtime view switching via CLI `--view` and WS `set_view` from the dashboard
- [x] Scripted synthetic demo reel (`--demo` / default offline) for screenshots & video
- [x] Static project site (`site/`) + GitHub Pages workflow
- [x] Foot-strike detection with EMA ankle smoothing + refractory window
- [x] Person quality gate (skip biomechanics when torso/leg not reliable; arms expand ROI)
- [x] One Euro landmark temporal filter (before biomechanics; `--no-filter` to disable)
- [x] Camera device picker (`--list-cameras`) + clearer macOS permission errors
- [x] Pose backend selector (`--backend blazepose|movenet|yolo`) + COCO→BlazePose remap
- [x] MoveNet Lightning + YOLOv8n-pose ONNX backends (`pose_coco`, full-frame)
- [x] Offline video file input (`--video`, ffmpeg) for batch analysis
- [x] FIT import (`--fit`) with cadence compare vs camera / video
- [x] JSON line stream on stdout + `ws://127.0.0.1:8080` metrics broadcast
- [x] Frame width/height in WS envelope for dashboard scaling
- [x] `scripts/fetch-model.sh` for BlazePose / MoveNet / YOLO ONNX
- [x] Unit tests for core biomechanics helpers
- [x] Planted-foot contact detection (leg-length normalised) re-timed to touchdown
- [x] Robust cadence (median stride) + rolling contact stats in every frame
- [x] MediaPipe-faithful BlazePose ROI (letterbox un-mapping, anchor order, aux alignment points)
- [x] View-independent valgus / crossover signs; crossover in cm
- [x] Segment-based cm/px calibration + facing hysteresis
- [x] Portrait video rotation, exact FPS timing, FIT stride→step cadence
- [x] Graceful Ctrl+C (FIT summary), fail-fast WS bind
- [x] CI: fmt, clippy (default + onnx), tests, web lint/build
- [x] README with architecture overview + quickstart

## Next

- [ ] Tauri / sidecar packaging for a single native install
- [ ] Homebrew formula via `homebrew-tap`

## Later

- [ ] Multi-person select (treadmill lane / closest ROI)
- [ ] Session recording to disk (JSONL + contact-frame stills)
- [ ] Benchmarks: target sustained 60 FPS @ 720p on Apple Silicon
- [ ] Optional GPU EP for `ort` (CoreML / CUDA)
