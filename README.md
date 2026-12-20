# open-gait

Open-source **real-time running gait analysis**: camera (side / front / back) → BlazePose ONNX → biomechanics metrics → JSON / WebSocket dashboard (**Open Gait Dashboard**).

```text
Camera (60 FPS) ──► Detector ROI ──► Landmark pose (33 pts)
                                            │
                                            ▼
                                   Biomechanics by view
                                   (side: cadence, knee, lean, overstride
                                    front/back: hip drop, valgus, crossover)
                                            │
                          ┌─────────────────┴─────────────────┐
                          ▼                                   ▼
                     stdout JSON                      ws://127.0.0.1:8080
                                                              │
                                                              ▼
                                                    web/ (React dashboard)
```

## Features

- Live capture, **offline video** (`--video`, ffmpeg), or **scripted synthetic demo**
- BlazePose person detector + oriented ROI + landmark ONNX
- **Multi-view form**: side (sagittal) and front / back (frontal plane)
- Side metrics: cadence (SPM), knee flexion, torso lean, overstride (px / cm)
- Front/back metrics: hip drop, trunk lateral lean, knee valgus, crossover
- **FIT compare** (`--fit`): align Garmin/ANT+ cadence (and HR/speed) to camera or video time
- Throttled JPEG preview + skeleton overlay (toggle video off for privacy)
- Side-view calibration (`--facing`, `--height-cm`)
- Web UI view switcher (sends `set_view` over WebSocket)
- Session recording, slow-mo scrub, PDF/JSON debrief in the web UI

## Screenshots
<img width="1169" height="994" alt="Screenshot 2026-10-02 at 22 37 55" src="https://github.com/user-attachments/assets/199cd9dc-da7f-4b3c-b993-cd2b5b567735" />

<img width="1133" height="987" alt="Screenshot 2026-10-02 at 22 38 05" src="https://github.com/user-attachments/assets/69272518-90f9-40a4-8429-e15e3bdb7cfe" />


## Demo reel (screenshots & video)

The default non-live build runs a **70-second looping demo** with a stick-figure runner and changing gait scenarios — ideal for recording a repo walkthrough without a treadmill setup.

| Phase | Approx. window | What changes |
| --- | --- | --- |
| Steady | 0–12 s | ~175 SPM baseline |
| Overstride | 12–24 s | ankle ahead of hip |
| High cadence | 24–34 s | ~190 SPM |
| Forward lean | 34–44 s | larger torso lean |
| Frontal form | 44–58 s | hip drop / valgus / crossover (switch UI to **Front**) |
| Recovery | 58–70 s | back toward baseline |

```bash
# Terminal 1 — synthetic demo backend (JPEG preview on)
make demo
# or: cargo run --release -- --demo --preview-fps 15 --facing right

# Terminal 2 — dashboard
make web
# or: cd web && npm install && npm run dev
```

Open http://localhost:5173. Use the header **Side / Front / Back** control during the *frontal-form* phase for frontal metrics cards. Tip: leave **Video on** while filming; use **Video off** for skeleton-only shots.

## Models (not in git)

ONNX weights are **not committed** (see `*.onnx` in `.gitignore`). They are large binaries (~26 MB total) and come from an upstream conversion of MediaPipe models.

**Download once** (only needed for ONNX inference):

```bash
./scripts/fetch-model.sh            # BlazePose (default)
./scripts/fetch-model.sh movenet    # MoveNet Lightning
./scripts/fetch-model.sh yolo       # YOLOv8n-pose
./scripts/fetch-model.sh all
```

| File | Backend | Role |
| --- | --- | --- |
| `models/blazepose_landmark_full.onnx` | blazepose | 33 body landmarks |
| `models/pose_detection.onnx` | blazepose | Person detector → ROI |
| `models/movenet_lightning.onnx` | movenet | COCO-17 full-frame |
| `models/yolov8n-pose.onnx` | yolo | COCO-17 full-frame |

Sources: [blaze_models_onnxruntime](https://github.com/bolducmanuel/blaze_models_onnxruntime), [Xenova MoveNet](https://huggingface.co/Xenova/movenet-singlepose-lightning), [Xenova YOLOv8-pose](https://huggingface.co/Xenova/yolov8-pose-onnx). Detail in [`models/README.md`](models/README.md).

## Requirements

- Rust (stable)
- Node.js 20+ (for the dashboard)
- Camera permission for your terminal app when using `--live` (macOS: System Settings → Privacy & Security → Camera)
- Optional: `--features camera,onnx` for live inference
- Optional: [ffmpeg](https://ffmpeg.org/) on `PATH` for `--video` (uses `ffmpeg` + `ffprobe`)

## Quick start

### Synthetic demo (no camera / no models)

```bash
cargo run --release -- --demo --preview-fps 15 --facing right
```

### Live camera + ONNX

```bash
./scripts/fetch-model.sh

# Discover device indexes (macOS: grant Camera permission to your terminal first)
cargo run --release --features camera -- --list-cameras

cargo run --release --features camera,onnx -- \
  --live --device 0 \
  --model models/blazepose_landmark_full.onnx \
  --detector models/pose_detection.onnx \
  --view side \
  --facing auto \
  --height-cm 175 \
  --preview-fps 12
```

Metrics stream on **`ws://127.0.0.1:8080`**. Switch **Side / Front / Back** in the dashboard header to change which plane is analysed (no restart needed).

### Offline video + FIT compare

Decode a recording with ffmpeg (batch by default; use `--realtime` to pace to native FPS). Optionally overlay a `.fit` activity for cadence delta in the dashboard.

```bash
# Batch-analyse a treadmill clip (needs models + ffmpeg)
cargo run --release --features onnx -- \
  --video ~/Movies/run.mp4 \
  --model models/blazepose_landmark_full.onnx \
  --detector models/pose_detection.onnx \
  --view side --facing right --height-cm 175 \
  --preview-fps 12

# Same clip vs a Garmin / watch FIT (align timelines with --fit-offset-secs)
cargo run --release --features onnx -- \
  --video ~/Movies/run.mp4 \
  --fit ~/Activities/Activity.fit \
  --fit-offset-secs 0 \
  --model models/blazepose_landmark_full.onnx \
  --detector models/pose_detection.onnx \
  --preview-fps 12

# Live camera + FIT (watch and camera started together, or tune offset)
cargo run --release --features camera,onnx -- \
  --live --fit ~/Activities/Activity.fit \
  --model models/blazepose_landmark_full.onnx \
  --detector models/pose_detection.onnx
```

Each `gait_metrics` frame may include a `fit` object (`cadence_spm`, `heart_rate_bpm`, `speed_mps`, `cadence_delta_spm`). Running cadence in FIT files is stored per stride (one foot), so open-gait doubles it to steps/min (and adds `fractional_cadence`) before comparing. When the video ends or you press Ctrl+C, a `fit_summary` message reports mean absolute cadence error.

Portrait phone clips are handled: rotation metadata is read with ffprobe so frames decode at the displayed orientation. Pass `--height-cm` for centimetre outputs; only the synthetic demo assumes a stature (175 cm).

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--demo` | Scripted synthetic reel (also default without `--live` / `--video` / `--model`) |
| `--live` | Use webcam (needs `--features camera`) |
| `--video PATH` | Offline file via ffmpeg (mutually exclusive with `--live`) |
| `--realtime` | Pace `--video` to native FPS (default: decode ASAP) |
| `--fit PATH` | Garmin / ANT+ `.fit` for cadence compare |
| `--fit-offset-secs` | Add to camera/video time when sampling FIT (`t_fit = t_cam + offset`) |
| `--list-cameras` | Print device indexes and exit |
| `--device N` | Camera index (default `0`) |
| `--backend blazepose\|movenet\|yolo` | Pose family (MoveNet/YOLO remap COCO-17 → BlazePose-33) |
| `--model` / `--detector` | Landmark ONNX (+ BlazePose detector; unused for movenet/yolo) |
| `--no-filter` | Disable One Euro landmark smoothing |
| `--filter-min-cutoff` / `--filter-beta` | Tune One Euro filter (pixel units; default β = 0.1 keeps contact timing within ~1 frame) |
| `--view side\|front\|back` | Initial camera viewpoint (override from web UI) |
| `--facing left\|right\|auto` | Side-view run direction |
| `--height-cm` | Enables overstride / crossover in centimetres (scale from thigh + shank length) |
| `--preview-fps` | JPEG preview rate over WS (`0` = off) |
| `--no-ws` | Stdout only |

### Dashboard

```bash
cd web
npm install
npm run dev
```

Open http://localhost:5173 — it connects to the local WebSocket automatically and reconnects if the backend restarts. Point it at another backend with `?ws=ws://host:port`.

### How the metrics are measured

- **Foot contact**: end of the late-swing ankle descent, with speeds normalised by leg length (resolution-independent). The contact is re-timed to the touchdown frame, so knee flexion and overstride are measured at initial contact, not a few frames into stance.
- **Cadence**: median same-foot stride interval, so an occluded far leg or an occasional missed strike doesn't skew it.
- **Overstride / knee @ IC**: per contact, plus rolling averages over the last 8 contacts (`contact_stats`). Overstride ratio is signed: ≤ 0 means the foot lands under or behind the hip.
- **Valgus / crossover**: the medial direction comes from the pelvis in the image, so front view, back view, and mirrored webcams all report the same sign.

## Layout

```text
open-gait/
├── src/                 # Rust binary
│   ├── main.rs          # CLI, WS server, pipeline
│   ├── camera.rs        # Capture (live / synthetic / video)
│   ├── video.rs         # Offline file decode via ffmpeg
│   ├── fit.rs           # FIT import + cadence compare
│   ├── demo.rs          # Scripted gait reel + stick-figure frames
│   ├── filter.rs        # One Euro landmark temporal filter
│   ├── pose.rs          # BlazePose ONNX + synthetic estimator
│   ├── pose_backend.rs  # Backend selector + COCO→BlazePose remap
│   ├── pose_coco.rs     # MoveNet / YOLO-Pose ONNX (COCO-17)
│   ├── biomechanics.rs  # Side + frontal metrics
│   ├── view.rs          # CameraView (side/front/back)
│   ├── calibration.rs   # Facing + px→cm
│   └── preview.rs       # JPEG encode for WS
├── site/                # Project landing page (GitHub Pages)
├── models/              # ONNX files (downloaded, not committed)
├── scripts/fetch-model.sh
├── web/                 # Open Gait React dashboard
├── ROADMAP.md           # Rust backlog
└── web/ROADMAP.md       # Frontend backlog
```

## Development

```bash
cargo test
cargo check --features camera,onnx

cd web && npm run build
```

## License

This project is licensed under the **GNU General Public License v3.0 only** — see [`LICENSE`](LICENSE) and the `license` field in `Cargo.toml`.
