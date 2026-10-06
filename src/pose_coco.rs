//! MoveNet / YOLO-Pose backends: COCO-17 keypoints remapped to BlazePose-33.
//!
//! ONNX session wrappers require `--features onnx`. Pure parse / preprocess
//! helpers are always available for unit tests.

use crate::biomechanics::Keypoint;
use crate::camera::Frame;
use crate::pose_backend::coco17_to_blazepose33;
use anyhow::{bail, Result};
use std::time::Instant;

#[cfg(feature = "onnx")]
use crate::biomechanics::PoseFrame;
#[cfg(feature = "onnx")]
use crate::pose::PoseEstimator;
#[cfg(feature = "onnx")]
use anyhow::Context;

const COCO_KPTS: usize = 17;
const MOVENET_SCORE_THRESH: f32 = 0.2;
const YOLO_SCORE_THRESH: f32 = 0.25;

/// Letterbox metadata for undoing model-space → frame-space mapping.
#[derive(Debug, Clone, Copy)]
pub struct Letterbox {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub model_w: f32,
    pub model_h: f32,
}

impl Letterbox {
    pub fn model_xy_to_frame(&self, mx: f32, my: f32) -> (f32, f32) {
        let x = (mx - self.pad_x) / self.scale;
        let y = (my - self.pad_y) / self.scale;
        (x, y)
    }
}

/// Parse MoveNet output `[1,1,17,3]` (or flat 51) as `[y, x, score]` in 0–1
/// relative to the letterboxed model canvas.
pub fn parse_movenet_output(data: &[f32], lb: Letterbox, frame_w: f32, frame_h: f32) -> Result<Vec<Keypoint>> {
    if data.len() < COCO_KPTS * 3 {
        bail!("MoveNet output too short: got {} floats, need ≥{}", data.len(), COCO_KPTS * 3);
    }
    let mut coco = Vec::with_capacity(COCO_KPTS);
    for i in 0..COCO_KPTS {
        let base = i * 3;
        let y_n = data[base];
        let x_n = data[base + 1];
        let score = data[base + 2].clamp(0.0, 1.0);
        let mx = x_n * lb.model_w;
        let my = y_n * lb.model_h;
        let (x, y) = lb.model_xy_to_frame(mx, my);
        let conf = if score >= MOVENET_SCORE_THRESH { score } else { 0.0 };
        coco.push(Keypoint::new(
            x.clamp(-frame_w * 0.05, frame_w * 1.05),
            y.clamp(-frame_h * 0.05, frame_h * 1.05),
            conf,
        ));
    }
    Ok(coco)
}

/// Parse Ultralytics YOLO-Pose output layout `[1, 56, N]` (xywh + conf + 17×3 kpts).
///
/// Channels-first: value for channel `c`, anchor `i` is at `data[c * n + i]`.
pub fn parse_yolo_pose_output(
    data: &[f32],
    channels: usize,
    anchors: usize,
    lb: Letterbox,
    frame_w: f32,
    frame_h: f32,
) -> Result<(Vec<Keypoint>, f32)> {
    if channels < 5 + COCO_KPTS * 3 {
        bail!("YOLO-Pose channels={channels}, expected ≥{}", 5 + COCO_KPTS * 3);
    }
    if data.len() < channels * anchors {
        bail!(
            "YOLO-Pose tensor short: {} floats for {}×{}",
            data.len(),
            channels,
            anchors
        );
    }

    let mut best_i = 0usize;
    let mut best_score = YOLO_SCORE_THRESH;
    let mut found = false;
    for i in 0..anchors {
        let s = data[4 * anchors + i];
        if s > best_score {
            best_score = s;
            best_i = i;
            found = true;
        }
    }
    if !found {
        return Ok((vec![Keypoint::new(0.0, 0.0, 0.0); COCO_KPTS], 0.0));
    }

    let mut coco = Vec::with_capacity(COCO_KPTS);
    for k in 0..COCO_KPTS {
        let base_c = 5 + k * 3;
        let mx = data[base_c * anchors + best_i];
        let my = data[(base_c + 1) * anchors + best_i];
        let vis = data[(base_c + 2) * anchors + best_i].clamp(0.0, 1.0);
        let (x, y) = lb.model_xy_to_frame(mx, my);
        coco.push(Keypoint::new(
            x.clamp(-frame_w * 0.05, frame_w * 1.05),
            y.clamp(-frame_h * 0.05, frame_h * 1.05),
            vis * best_score,
        ));
    }
    Ok((coco, best_score))
}

/// Resize RGB frame into a model canvas with gray (or zero) letterbox padding.
pub fn letterbox_rgb(
    frame: &Frame,
    model_w: usize,
    model_h: usize,
    pad_value: u8,
) -> (Vec<u8>, Letterbox) {
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let scale = (model_w as f32 / src_w as f32).min(model_h as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).max(1).min(model_w);
    let new_h = ((src_h as f32 * scale).round() as usize).max(1).min(model_h);
    let pad_x = (model_w - new_w) / 2;
    let pad_y = (model_h - new_h) / 2;

    let mut canvas = vec![pad_value; model_w * model_h * 3];
    for dy in 0..new_h {
        let sy = ((dy as f32 + 0.5) / scale - 0.5).clamp(0.0, (src_h.saturating_sub(1)) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h.saturating_sub(1));
        let fy = sy - y0 as f32;
        for dx in 0..new_w {
            let sx = ((dx as f32 + 0.5) / scale - 0.5).clamp(0.0, (src_w.saturating_sub(1)) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w.saturating_sub(1));
            let fx = sx - x0 as f32;
            let out_i = ((pad_y + dy) * model_w + (pad_x + dx)) * 3;
            for c in 0..3 {
                let p00 = frame.data[(y0 * src_w + x0) * 3 + c] as f32;
                let p10 = frame.data[(y0 * src_w + x1) * 3 + c] as f32;
                let p01 = frame.data[(y1 * src_w + x0) * 3 + c] as f32;
                let p11 = frame.data[(y1 * src_w + x1) * 3 + c] as f32;
                let top = p00 + (p10 - p00) * fx;
                let bot = p01 + (p11 - p01) * fx;
                canvas[out_i + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    (
        canvas,
        Letterbox {
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            model_w: model_w as f32,
            model_h: model_h as f32,
        },
    )
}

#[cfg(feature = "onnx")]
fn pose_presence_from_coco(coco: &[Keypoint]) -> f32 {
    let mut sum = 0.0f32;
    let mut n = 0u32;
    // Torso + legs matter most for gait.
    for &i in &[5usize, 6, 11, 12, 13, 14, 15, 16] {
        if let Some(kp) = coco.get(i) {
            sum += kp.confidence;
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f32).clamp(0.0, 1.0)
    }
}

#[cfg(feature = "onnx")]
fn finish_pose_frame(
    frame: &Frame,
    pipeline_start: Instant,
    coco: Vec<Keypoint>,
    pose_presence: f32,
) -> PoseFrame {
    let landmarks = coco17_to_blazepose33(&coco);
    let person_detected = crate::biomechanics::assess_person_quality(&landmarks, pose_presence);
    PoseFrame {
        frame_index: frame.frame_index,
        timestamp_secs: frame.timestamp.duration_since(pipeline_start).as_secs_f64(),
        landmarks,
        roi: None,
        pose_presence,
        person_detected,
    }
}

#[cfg(feature = "onnx")]
mod onnx_impl {
    use super::*;
    use ort::session::Session;
    use ort::value::{Outlet, TensorRef, ValueType};

    pub struct MoveNetPose {
        session: Session,
        input_name: String,
        model_w: usize,
        model_h: usize,
    }

    impl MoveNetPose {
        pub fn load(path: &str) -> Result<Self> {
            let session = Session::builder()?
                .commit_from_file(path)
                .map_err(|e| anyhow::anyhow!("load MoveNet ONNX ({path}): {e}"))?;
            let input = session
                .inputs()
                .first()
                .context("MoveNet ONNX has no inputs")?;
            let input_name = input.name().to_string();
            let (model_h, model_w) = dims_hwc(input);
            tracing::info!("MoveNet loaded from {path} (input {model_w}x{model_h} int32 NHWC)");
            Ok(Self {
                session,
                input_name,
                model_w,
                model_h,
            })
        }
    }

    impl PoseEstimator for MoveNetPose {
        fn estimate(&mut self, frame: &Frame, pipeline_start: Instant) -> Result<PoseFrame> {
            let (rgb, lb) = letterbox_rgb(frame, self.model_w, self.model_h, 0);
            let input: Vec<i32> = rgb.iter().map(|&v| v as i32).collect();
            let shape = [1i64, self.model_h as i64, self.model_w as i64, 3];
            let outputs = self.session.run(ort::inputs![
                self.input_name.as_str() => TensorRef::from_array_view((shape, input.as_slice()))?
            ])?;

            let mut coco = None;
            for (_name, value) in outputs.iter() {
                if let Ok((_shape, data)) = value.try_extract_tensor::<f32>() {
                    if data.len() >= COCO_KPTS * 3 {
                        coco = Some(parse_movenet_output(
                            data,
                            lb,
                            frame.width as f32,
                            frame.height as f32,
                        )?);
                        break;
                    }
                }
            }
            let coco = coco.context("MoveNet: no [1,1,17,3] float output")?;
            let presence = pose_presence_from_coco(&coco);
            Ok(finish_pose_frame(frame, pipeline_start, coco, presence))
        }
    }

    pub struct YoloPose {
        session: Session,
        input_name: String,
        model_w: usize,
        model_h: usize,
    }

    impl YoloPose {
        pub fn load(path: &str) -> Result<Self> {
            let session = Session::builder()?
                .commit_from_file(path)
                .map_err(|e| anyhow::anyhow!("load YOLO-Pose ONNX ({path}): {e}"))?;
            let input = session
                .inputs()
                .first()
                .context("YOLO-Pose ONNX has no inputs")?;
            let input_name = input.name().to_string();
            let (model_h, model_w) = dims_nchw(input);
            tracing::info!("YOLO-Pose loaded from {path} (input {model_w}x{model_h} float NCHW)");
            Ok(Self {
                session,
                input_name,
                model_w,
                model_h,
            })
        }
    }

    impl PoseEstimator for YoloPose {
        fn estimate(&mut self, frame: &Frame, pipeline_start: Instant) -> Result<PoseFrame> {
            let (rgb, lb) = letterbox_rgb(frame, self.model_w, self.model_h, 114);
            // NCHW float in 0..1
            let mut input = vec![0f32; 3 * self.model_w * self.model_h];
            let plane = self.model_w * self.model_h;
            for i in 0..plane {
                input[i] = rgb[i * 3] as f32 / 255.0;
                input[plane + i] = rgb[i * 3 + 1] as f32 / 255.0;
                input[2 * plane + i] = rgb[i * 3 + 2] as f32 / 255.0;
            }
            let shape = [1i64, 3, self.model_h as i64, self.model_w as i64];
            let outputs = self.session.run(ort::inputs![
                self.input_name.as_str() => TensorRef::from_array_view((shape, input.as_slice()))?
            ])?;

            let mut best = None;
            for (_name, value) in outputs.iter() {
                if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
                    let shape: Vec<i64> = shape.iter().copied().collect();
                    // [1, 56, N] or [1, 57, N]
                    if shape.len() == 3 && shape[0] == 1 && shape[1] >= 56 {
                        let channels = shape[1] as usize;
                        let anchors = shape[2] as usize;
                        let (coco, score) = parse_yolo_pose_output(
                            data,
                            channels,
                            anchors,
                            lb,
                            frame.width as f32,
                            frame.height as f32,
                        )?;
                        best = Some((coco, score));
                        break;
                    }
                }
            }
            let (coco, score) = best.context("YOLO-Pose: no [1,56,N] float output")?;
            let presence = pose_presence_from_coco(&coco).max(score);
            Ok(finish_pose_frame(frame, pipeline_start, coco, presence))
        }
    }

    fn dims_hwc(input: &Outlet) -> (usize, usize) {
        match input.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[1] > 0 && shape[2] > 0 => {
                (shape[1] as usize, shape[2] as usize)
            }
            _ => (192, 192),
        }
    }

    fn dims_nchw(input: &Outlet) -> (usize, usize) {
        match input.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 => {
                (shape[2] as usize, shape[3] as usize)
            }
            _ => (640, 640),
        }
    }
}

#[cfg(feature = "onnx")]
pub use onnx_impl::{MoveNetPose, YoloPose};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movenet_parses_normalized_yx() {
        let mut data = vec![0f32; 17 * 3];
        // left hip at model center
        data[11 * 3] = 0.5; // y
        data[11 * 3 + 1] = 0.5; // x
        data[11 * 3 + 2] = 0.9;
        let lb = Letterbox {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            model_w: 192.0,
            model_h: 192.0,
        };
        let coco = parse_movenet_output(&data, lb, 192.0, 192.0).unwrap();
        assert!((coco[11].x - 96.0).abs() < 1e-3);
        assert!((coco[11].y - 96.0).abs() < 1e-3);
        assert!((coco[11].confidence - 0.9).abs() < 1e-5);
    }

    #[test]
    fn yolo_picks_highest_conf_anchor() {
        let channels = 56usize;
        let anchors = 4usize;
        let mut data = vec![0f32; channels * anchors];
        // anchor 2 wins
        data[4 * anchors + 2] = 0.8;
        // nose keypoint at (100, 50)
        data[5 * anchors + 2] = 100.0;
        data[6 * anchors + 2] = 50.0;
        data[7 * anchors + 2] = 0.9;
        let lb = Letterbox {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            model_w: 640.0,
            model_h: 640.0,
        };
        let (coco, score) = parse_yolo_pose_output(&data, channels, anchors, lb, 640.0, 640.0).unwrap();
        assert!((score - 0.8).abs() < 1e-5);
        assert!((coco[0].x - 100.0).abs() < 1e-3);
        assert!((coco[0].y - 50.0).abs() < 1e-3);
    }

    #[test]
    fn letterbox_preserves_aspect() {
        let frame = Frame {
            width: 200,
            height: 100,
            data: vec![128u8; 200 * 100 * 3],
            frame_index: 0,
            timestamp: Instant::now(),
        };
        let (_rgb, lb) = letterbox_rgb(&frame, 192, 192, 0);
        assert!((lb.scale - 192.0 / 200.0).abs() < 1e-4);
        assert!(lb.pad_y > 0.0);
    }
}
