//! Pose estimation: 33 BlazePose-compatible landmarks from RGB frames.
//!
//! Default build ships a deterministic synthetic demo estimator (see `demo`).
//! Enable the `onnx` feature and pass `--model path/to/blazepose.onnx` for
//! real ONNX Runtime inference. Optionally pass `--detector` (or place
//! `pose_detection.onnx` next to the landmark model) for MediaPipe-style ROI.

use crate::biomechanics::PoseFrame;
use crate::camera::Frame;
use crate::demo;
use crate::pose_backend::PoseBackendKind;
use crate::view::CameraView;
use anyhow::{bail, Result};
use std::sync::{Arc, Mutex};

/// Trait implemented by all pose backends.
///
/// Not `Send` so backends can hold non-thread-safe session state; the estimator
/// lives on the same dedicated pipeline thread as the camera.
pub trait PoseEstimator {
    fn estimate(&mut self, frame: &Frame) -> Result<PoseFrame>;
}

/// Synthetic demo pose that mirrors the stick-figure camera and follows `view`.
pub struct SyntheticPose {
    view: Arc<Mutex<CameraView>>,
}

impl PoseEstimator for SyntheticPose {
    fn estimate(&mut self, frame: &Frame) -> Result<PoseFrame> {
        let t = frame.timestamp_secs;
        let view = *self.view.lock().unwrap();
        let landmarks = demo::landmarks(t, view, frame.width as f32, frame.height as f32);
        Ok(PoseFrame {
            frame_index: frame.frame_index,
            timestamp_secs: t,
            landmarks,
            roi: None,
            pose_presence: 1.0,
            person_detected: true,
        })
    }
}

/// Build a pose estimator for the selected backend.
///
/// Without `--model`, BlazePose falls back to the synthetic demo estimator.
pub fn open_estimator(
    model_path: Option<&str>,
    detector_path: Option<&str>,
    view: Arc<Mutex<CameraView>>,
    backend: PoseBackendKind,
) -> Result<Box<dyn PoseEstimator>> {
    match (model_path, backend) {
        (Some(path), _) => load_onnx(path, detector_path, backend),
        (None, PoseBackendKind::BlazePose) => Ok(Box::new(SyntheticPose { view })),
        (None, other) => bail!(
            "--backend {0} requires --model (run ./scripts/fetch-model.sh {0})",
            other.as_str()
        ),
    }
}

#[cfg(feature = "onnx")]
fn load_onnx(
    path: &str,
    detector_path: Option<&str>,
    backend: PoseBackendKind,
) -> Result<Box<dyn PoseEstimator>> {
    Ok(match backend {
        PoseBackendKind::BlazePose => Box::new(OnnxPose::load(path, detector_path)?),
        PoseBackendKind::MoveNet => Box::new(crate::pose_coco::MoveNetPose::load(path)?),
        PoseBackendKind::YoloPose => Box::new(crate::pose_coco::YoloPose::load(path)?),
    })
}

#[cfg(not(feature = "onnx"))]
fn load_onnx(
    path: &str,
    _detector_path: Option<&str>,
    backend: PoseBackendKind,
) -> Result<Box<dyn PoseEstimator>> {
    bail!(
        "--model {path} ({}) needs the `onnx` feature. Rebuild with \
         `--features onnx`, or omit `--model` for the synthetic demo.",
        backend.as_str()
    )
}

#[cfg(feature = "onnx")]
mod onnx_backend {
    //! BlazePose two-stage pipeline, following MediaPipe's
    //! `pose_detection_cpu` / `pose_landmark_by_roi_cpu` graphs.

    use super::*;
    use crate::biomechanics::Keypoint;
    use ort::session::Session;
    use ort::value::TensorRef;
    use std::path::Path;

    const DETECT_SIZE: usize = 224;
    const DETECT_ANCHORS: usize = 2254;
    const LANDMARK_SIZE: usize = 256;
    const LANDMARK_STRIDE: usize = 5;
    const BODY_LANDMARKS: usize = 33;
    /// 33 body + 2 auxiliary ROI points (+ 4 unused) in the 195-float tensor.
    const ALL_LANDMARKS: usize = 39;
    const DETECT_EVERY: u32 = 15;
    const SCORE_THRESH: f32 = 0.5;
    /// Drop tracked ROI after this many failed detector polls.
    const DETECT_MISS_LIMIT: u32 = 3;
    const PRESENCE_THRESH: f32 = 0.55;
    /// MediaPipe `RectTransformationCalculator` scale for pose ROIs.
    const ROI_SCALE: f32 = 1.25;

    /// Oriented square ROI in original frame pixels (MediaPipe-style).
    #[derive(Clone, Copy, Debug)]
    struct OrientedRoi {
        cx: f32,
        cy: f32,
        size: f32,
        /// Radians; 0 = upright (body axis along −Y).
        angle: f32,
    }

    impl OrientedRoi {
        /// MediaPipe `AlignmentPointsRectsCalculator`: square centred on `center`
        /// (hip midpoint) whose radius reaches `scale_pt`, rotated so
        /// center → scale_pt points up in the crop.
        fn from_alignment(center: [f32; 2], scale_pt: [f32; 2]) -> Option<Self> {
            let dx = scale_pt[0] - center[0];
            let dy = scale_pt[1] - center[1];
            let dist = dx.hypot(dy);
            (dist >= 4.0).then(|| Self {
                cx: center[0],
                cy: center[1],
                size: 2.0 * dist * ROI_SCALE,
                angle: dx.atan2(-dy),
            })
        }

        fn clamp_to_frame(mut self, fw: f32, fh: f32) -> Self {
            self.size = self.size.clamp(32.0, fw.max(fh) * 1.5);
            self.cx = self.cx.clamp(0.0, fw);
            self.cy = self.cy.clamp(0.0, fh);
            self
        }

        fn ema(self, other: Self, alpha: f32) -> Self {
            let sin = self.angle.sin() * (1.0 - alpha) + other.angle.sin() * alpha;
            let cos = self.angle.cos() * (1.0 - alpha) + other.angle.cos() * alpha;
            Self {
                cx: self.cx * (1.0 - alpha) + other.cx * alpha,
                cy: self.cy * (1.0 - alpha) + other.cy * alpha,
                size: self.size * (1.0 - alpha) + other.size * alpha,
                angle: sin.atan2(cos),
            }
        }

        /// Map a point in model pixel space → original frame pixels.
        fn model_to_frame(&self, mx: f32, my: f32, model_size: f32) -> (f32, f32) {
            let half = model_size * 0.5;
            let s = self.size / model_size;
            let lx = (mx - half) * s;
            let ly = (my - half) * s;
            let (ca, sa) = (self.angle.cos(), self.angle.sin());
            (self.cx + lx * ca - ly * sa, self.cy + lx * sa + ly * ca)
        }
    }

    /// Axis-aligned letterbox used for full-frame model input.
    #[derive(Clone, Copy, Debug)]
    struct Letterbox {
        scale: f32,
        pad_x: f32,
        pad_y: f32,
    }

    impl Letterbox {
        fn model_to_frame(&self, mx: f32, my: f32) -> (f32, f32) {
            (
                (mx - self.pad_x) / self.scale,
                (my - self.pad_y) / self.scale,
            )
        }
    }

    enum CropMeta {
        Letterbox(Letterbox),
        Oriented(OrientedRoi),
    }

    impl CropMeta {
        fn model_to_frame(&self, mx: f32, my: f32) -> (f32, f32) {
            match self {
                Self::Letterbox(lb) => lb.model_to_frame(mx, my),
                Self::Oriented(roi) => roi.model_to_frame(mx, my, LANDMARK_SIZE as f32),
            }
        }
    }

    pub struct OnnxPose {
        detector: Option<Session>,
        detector_input: String,
        landmark: Session,
        landmark_input: String,
        anchors: Vec<[f32; 2]>,
        roi: Option<OrientedRoi>,
        frames_since_detect: u32,
        detect_misses: u32,
    }

    impl OnnxPose {
        pub fn load(landmark_path: &str, detector_path: Option<&str>) -> Result<Self> {
            let landmark = Session::builder()?
                .commit_from_file(landmark_path)
                .map_err(|e| anyhow::anyhow!("load landmark ONNX: {e}"))?;
            let landmark_input = landmark
                .inputs()
                .first()
                .map(|i| i.name().to_string())
                .unwrap_or_else(|| "input_1".into());

            let detector_file = resolve_detector_path(landmark_path, detector_path);
            let (detector, detector_input) = if let Some(det_path) = detector_file {
                let session = Session::builder()?
                    .commit_from_file(&det_path)
                    .map_err(|e| anyhow::anyhow!("load detector ONNX ({det_path}): {e}"))?;
                let name = session
                    .inputs()
                    .first()
                    .map(|i| i.name().to_string())
                    .unwrap_or_else(|| "input_1".into());
                tracing::info!("pose detector loaded from {det_path}");
                (Some(session), name)
            } else {
                tracing::warn!(
                    "no pose detector found; falling back to full-frame letterbox (jittery). \
                     Pass --detector models/pose_detection.onnx or run ./scripts/fetch-model.sh"
                );
                (None, String::new())
            };

            Ok(Self {
                detector,
                detector_input,
                landmark,
                landmark_input,
                anchors: generate_anchors(),
                roi: None,
                frames_since_detect: DETECT_EVERY,
                detect_misses: 0,
            })
        }

        fn detect_person(&mut self, frame: &Frame) -> Result<Option<OrientedRoi>> {
            let Some(session) = self.detector.as_mut() else {
                return Ok(None);
            };
            let (input, lb) = preprocess_letterbox_full(frame, DETECT_SIZE);

            let shape = [1i64, DETECT_SIZE as i64, DETECT_SIZE as i64, 3];
            let outputs = session.run(ort::inputs![
                self.detector_input.as_str() => TensorRef::from_array_view((shape, input.as_slice()))?
            ])?;

            let mut coords: Option<Vec<f32>> = None;
            let mut scores: Option<Vec<f32>> = None;
            for (_name, value) in outputs.iter() {
                if let Ok((_shape, data)) = value.try_extract_tensor::<f32>() {
                    if data.len() == DETECT_ANCHORS * 12 {
                        coords = Some(data.to_vec());
                    } else if data.len() == DETECT_ANCHORS {
                        scores = Some(activate(data));
                    }
                }
            }

            let (Some(coords), Some(scores)) = (coords, scores) else {
                bail!("detector outputs missing (expected 2254×12 coords + 2254 scores)");
            };

            let Some((i, best_score)) = scores
                .iter()
                .copied()
                .enumerate()
                .take(self.anchors.len())
                .filter(|&(_, s)| s > SCORE_THRESH)
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                return Ok(None);
            };

            // `reverse_output_order`: box = (cx, cy, w, h), keypoints = (x, y),
            // offsets in input pixels relative to the anchor centre (fixed size).
            let ds = DETECT_SIZE as f32;
            let anchor = self.anchors[i];
            let keypoint = |k: usize| {
                let base = i * 12 + 4 + k * 2;
                let nx = coords[base] / ds + anchor[0];
                let ny = coords[base + 1] / ds + anchor[1];
                let (x, y) = lb.model_to_frame(nx * ds, ny * ds);
                [x, y]
            };
            // Keypoint 0 = hip centre, 1 = full-body scale / rotation point.
            let Some(roi) = OrientedRoi::from_alignment(keypoint(0), keypoint(1)) else {
                return Ok(None);
            };
            tracing::debug!(best_score, ?roi, "detector oriented ROI");
            Ok(Some(
                roi.clamp_to_frame(frame.width as f32, frame.height as f32),
            ))
        }
    }

    fn resolve_detector_path(landmark_path: &str, explicit: Option<&str>) -> Option<String> {
        if let Some(p) = explicit {
            return Some(p.to_string());
        }
        let parent = Path::new(landmark_path)
            .parent()
            .unwrap_or_else(|| Path::new("."));
        let candidate = parent.join("pose_detection.onnx");
        if candidate.is_file() {
            Some(candidate.to_string_lossy().into_owned())
        } else {
            None
        }
    }

    impl PoseEstimator for OnnxPose {
        fn estimate(&mut self, frame: &Frame) -> Result<PoseFrame> {
            let fw = frame.width as f32;
            let fh = frame.height as f32;

            let need_detect = self.detector.is_some()
                && (self.roi.is_none() || self.frames_since_detect >= DETECT_EVERY);
            if need_detect {
                if let Some(det) = self.detect_person(frame)? {
                    self.roi = Some(match self.roi {
                        Some(prev) => prev.ema(det, 0.45).clamp_to_frame(fw, fh),
                        None => det,
                    });
                    self.frames_since_detect = 0;
                    self.detect_misses = 0;
                } else {
                    self.detect_misses = self.detect_misses.saturating_add(1);
                    self.frames_since_detect = self.frames_since_detect.saturating_add(1);
                    if self.detect_misses >= DETECT_MISS_LIMIT {
                        tracing::debug!("clearing ROI after repeated detector misses");
                        self.roi = None;
                    }
                }
            } else {
                self.frames_since_detect = self.frames_since_detect.saturating_add(1);
            }

            let (input, meta) = match self.roi {
                Some(roi) => (
                    preprocess_oriented_roi(frame, roi, LANDMARK_SIZE),
                    CropMeta::Oriented(roi),
                ),
                None => {
                    let (input, lb) = preprocess_letterbox_full(frame, LANDMARK_SIZE);
                    (input, CropMeta::Letterbox(lb))
                }
            };

            let shape = [1i64, LANDMARK_SIZE as i64, LANDMARK_SIZE as i64, 3];
            let outputs = self.landmark.run(ort::inputs![
                self.landmark_input.as_str() => TensorRef::from_array_view((shape, input.as_slice()))?
            ])?;

            let mut parsed = None;
            let mut pose_presence = 1.0f32;
            for (_name, value) in outputs.iter() {
                if let Ok((_shape, data)) = value.try_extract_tensor::<f32>() {
                    match data.len() {
                        1 => pose_presence = sigmoid_if_logit(data[0]),
                        // Exact sizes only: the heatmap / segmentation outputs are larger.
                        n if n == ALL_LANDMARKS * LANDMARK_STRIDE
                            || n == BODY_LANDMARKS * LANDMARK_STRIDE =>
                        {
                            parsed = Some(parse_blazepose_landmarks(data, fw, fh, &meta));
                        }
                        _ => {}
                    }
                }
            }

            let (mut landmarks, aux) = parsed.ok_or_else(|| {
                anyhow::anyhow!(
                    "no BlazePose landmark tensor (expected {} floats)",
                    ALL_LANDMARKS * LANDMARK_STRIDE
                )
            })?;

            if pose_presence < PRESENCE_THRESH {
                for kp in &mut landmarks {
                    kp.confidence *= pose_presence;
                }
            }

            let person_detected =
                crate::biomechanics::assess_person_quality(&landmarks, pose_presence);

            // Track the next crop from the model's own alignment points (as MediaPipe does).
            if person_detected {
                if let Some(tracked) = aux.and_then(|[c, s]| OrientedRoi::from_alignment(c, s)) {
                    let tracked = tracked.clamp_to_frame(fw, fh);
                    self.roi = Some(match self.roi {
                        Some(prev) => prev.ema(tracked, 0.5).clamp_to_frame(fw, fh),
                        None => tracked,
                    });
                }
            } else if pose_presence < PRESENCE_THRESH {
                // Lost the person — force rediscovery on the next detect cycle.
                self.frames_since_detect = DETECT_EVERY;
            }

            Ok(PoseFrame {
                frame_index: frame.frame_index,
                timestamp_secs: frame.timestamp_secs,
                landmarks,
                roi: self.roi.map(|r| crate::biomechanics::DetectorRoi {
                    cx: r.cx,
                    cy: r.cy,
                    size: r.size,
                    angle_rad: r.angle,
                }),
                pose_presence,
                person_detected,
            })
        }
    }

    /// SSD anchors for the 224×224 pose detector (MediaPipe `SsdAnchorsCalculator`,
    /// fixed size, 2 anchors per layer). Consecutive layers sharing a stride are
    /// emitted together per grid cell, so the three stride-32 layers yield 6
    /// anchors per cell rather than three separate grids.
    fn generate_anchors() -> Vec<[f32; 2]> {
        const STRIDES: [usize; 5] = [8, 16, 32, 32, 32];
        let mut anchors = Vec::with_capacity(DETECT_ANCHORS);
        let mut layer = 0;
        while layer < STRIDES.len() {
            let stride = STRIDES[layer];
            let same = STRIDES[layer..]
                .iter()
                .take_while(|&&s| s == stride)
                .count();
            let grid = DETECT_SIZE.div_ceil(stride);
            for r in 0..grid {
                for c in 0..grid {
                    let center = [
                        (c as f32 + 0.5) / grid as f32,
                        (r as f32 + 0.5) / grid as f32,
                    ];
                    anchors.extend(std::iter::repeat_n(center, 2 * same));
                }
            }
            layer += same;
        }
        debug_assert_eq!(anchors.len(), DETECT_ANCHORS);
        anchors
    }

    /// Bilinear RGB sample → MediaPipe `[-1, 1]` range; `None` outside the frame.
    fn sample_bilinear(frame: &Frame, sx: f32, sy: f32) -> Option<[f32; 3]> {
        let src_w = frame.width as usize;
        let src_h = frame.height as usize;
        if sx < 0.0 || sy < 0.0 || sx > (src_w - 1) as f32 || sy > (src_h - 1) as f32 {
            return None;
        }
        let x0 = sx.floor() as usize;
        let y0 = sy.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let fx = sx - x0 as f32;
        let fy = sy - y0 as f32;
        let px = |x: usize, y: usize, c: usize| frame.data[(y * src_w + x) * 3 + c] as f32;
        Some(std::array::from_fn(|c| {
            let top = px(x0, y0, c) + (px(x1, y0, c) - px(x0, y0, c)) * fx;
            let bot = px(x0, y1, c) + (px(x1, y1, c) - px(x0, y1, c)) * fx;
            (top + (bot - top) * fy) / 127.5 - 1.0
        }))
    }

    fn preprocess_oriented_roi(frame: &Frame, roi: OrientedRoi, model_size: usize) -> Vec<f32> {
        let ms = model_size as f32;
        let mut canvas = vec![0f32; model_size * model_size * 3];
        for v in 0..model_size {
            for u in 0..model_size {
                let (sx, sy) = roi.model_to_frame(u as f32 + 0.5, v as f32 + 0.5, ms);
                if let Some(rgb) = sample_bilinear(frame, sx, sy) {
                    let out_i = (v * model_size + u) * 3;
                    canvas[out_i..out_i + 3].copy_from_slice(&rgb);
                }
            }
        }
        canvas
    }

    fn preprocess_letterbox_full(frame: &Frame, model_size: usize) -> (Vec<f32>, Letterbox) {
        let src_w = frame.width as f32;
        let src_h = frame.height as f32;
        let ms = model_size as f32;
        let scale = (ms / src_w).min(ms / src_h);
        let new_w = ((src_w * scale).round() as usize).clamp(1, model_size);
        let new_h = ((src_h * scale).round() as usize).clamp(1, model_size);
        let lb = Letterbox {
            scale,
            pad_x: ((model_size - new_w) / 2) as f32,
            pad_y: ((model_size - new_h) / 2) as f32,
        };

        let mut canvas = vec![0f32; model_size * model_size * 3];
        for v in 0..model_size {
            for u in 0..model_size {
                let (sx, sy) = lb.model_to_frame(u as f32 + 0.5, v as f32 + 0.5);
                if let Some(rgb) = sample_bilinear(frame, sx - 0.5, sy - 0.5) {
                    let out_i = (v * model_size + u) * 3;
                    canvas[out_i..out_i + 3].copy_from_slice(&rgb);
                }
            }
        }
        (canvas, lb)
    }

    /// Returns the 33 body landmarks plus the two auxiliary alignment points
    /// (hip centre, scale point) when the tensor carries them.
    fn parse_blazepose_landmarks(
        data: &[f32],
        frame_w: f32,
        frame_h: f32,
        meta: &CropMeta,
    ) -> (Vec<Keypoint>, Option<[[f32; 2]; 2]>) {
        let model_size = LANDMARK_SIZE as f32;
        let n = (data.len() / LANDMARK_STRIDE).min(ALL_LANDMARKS);
        let field = |i: usize, f: usize| data[i * LANDMARK_STRIDE + f];

        // Coordinates are 256-px crop space in the MediaPipe models; accept normalised too.
        let coords_are_pixels = [0usize, 11, 12, 23, 24]
            .iter()
            .any(|&i| field(i, 0).abs() > 1.5 || field(i, 1).abs() > 1.5);
        let to_frame = |i: usize| {
            let (mut mx, mut my) = (field(i, 0), field(i, 1));
            if !coords_are_pixels {
                mx *= model_size;
                my *= model_size;
            }
            meta.model_to_frame(mx, my)
        };

        let visibility = activate(&(0..BODY_LANDMARKS).map(|i| field(i, 3)).collect::<Vec<_>>());
        let presence = activate(&(0..BODY_LANDMARKS).map(|i| field(i, 4)).collect::<Vec<_>>());

        let landmarks = (0..BODY_LANDMARKS)
            .map(|i| {
                let (x, y) = to_frame(i);
                Keypoint::new(
                    x.clamp(-frame_w * 0.05, frame_w * 1.05),
                    y.clamp(-frame_h * 0.05, frame_h * 1.05),
                    visibility[i].min(presence[i]).clamp(0.0, 1.0),
                )
            })
            .collect();

        let aux = (n > BODY_LANDMARKS + 1).then(|| {
            let (cx, cy) = to_frame(BODY_LANDMARKS);
            let (sx, sy) = to_frame(BODY_LANDMARKS + 1);
            [[cx, cy], [sx, sy]]
        });
        (landmarks, aux)
    }

    /// Apply a sigmoid to a whole score tensor unless it already holds
    /// probabilities. Deciding per tensor (not per value) keeps the mapping
    /// monotonic: a logit of 0.9 must not outrank a logit of 1.1.
    fn activate(values: &[f32]) -> Vec<f32> {
        if values.iter().all(|v| (0.0..=1.0).contains(v)) {
            values.to_vec()
        } else {
            values.iter().map(|&v| sigmoid(v)).collect()
        }
    }

    fn sigmoid(v: f32) -> f32 {
        1.0 / (1.0 + (-v.clamp(-100.0, 100.0)).exp())
    }

    fn sigmoid_if_logit(v: f32) -> f32 {
        if (0.0..=1.0).contains(&v) {
            v
        } else {
            sigmoid(v)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn anchors_group_same_stride_layers_per_cell() {
            let a = generate_anchors();
            assert_eq!(a.len(), DETECT_ANCHORS);
            // 28×28×2 + 14×14×2 = 1960; then 6 anchors per 7×7 cell.
            let first_32 = &a[1960..1966];
            assert!(first_32.iter().all(|c| *c == [0.5 / 7.0, 0.5 / 7.0]));
            assert_eq!(a[1966], [1.5 / 7.0, 0.5 / 7.0]);
            assert_eq!(a[DETECT_ANCHORS - 1], [6.5 / 7.0, 6.5 / 7.0]);
        }

        #[test]
        fn letterbox_round_trips_frame_coords() {
            let frame = Frame {
                width: 1280,
                height: 720,
                data: vec![0; 1280 * 720 * 3],
                frame_index: 0,
                timestamp_secs: 0.0,
            };
            let (_, lb) = preprocess_letterbox_full(&frame, DETECT_SIZE);
            // Landscape → vertical padding; the top-left of the image is not model (0, 0).
            assert!(lb.pad_y > 40.0 && lb.pad_x == 0.0);
            let (x, y) = lb.model_to_frame(DETECT_SIZE as f32 * 0.25, DETECT_SIZE as f32 * 0.25);
            assert!((x - 320.0).abs() < 1.0, "x={x}");
            assert!((y - 40.0).abs() < 3.0, "y={y}");
        }

        #[test]
        fn alignment_roi_matches_mediapipe() {
            // Upright: scale point straight above the hip centre.
            let roi = OrientedRoi::from_alignment([400.0, 500.0], [400.0, 300.0]).unwrap();
            assert_eq!((roi.cx, roi.cy), (400.0, 500.0));
            assert!((roi.size - 500.0).abs() < 1e-3);
            assert!(roi.angle.abs() < 1e-6);
            // Crop "up" maps back toward the scale point.
            let (_, top_y) = roi.model_to_frame(128.0, 0.0, 256.0);
            assert!(top_y < roi.cy);
        }

        #[test]
        fn activation_is_monotonic_across_logits() {
            let p = activate(&[0.9, 1.1, -2.0, 6.0]);
            assert!(p[0] < p[1], "{p:?}");
            assert!(p.iter().all(|v| (0.0..=1.0).contains(v)));
            // Already-probability tensors pass through.
            assert_eq!(activate(&[0.2, 0.9]), vec![0.2, 0.9]);
        }
    }
}

#[cfg(feature = "onnx")]
pub use onnx_backend::OnnxPose;
