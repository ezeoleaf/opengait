//! Scripted synthetic runner for demos, screenshots, and offline CI.
//!
//! Cycles through gait scenarios so the dashboard shows changing metrics
//! without a camera or ONNX models. Landmark math is shared by the synthetic
//! camera (JPEG stick figure) and the synthetic pose estimator.

use crate::biomechanics::{Keypoint, Landmark};
use crate::view::CameraView;

/// Named scenarios in the looping demo reel (~70 s cycle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemoPhase {
    /// Clean ~175 SPM run — good baseline screenshot.
    Steady,
    /// Exaggerated overstride (ankle ahead of hip).
    Overstride,
    /// High cadence ~190 SPM.
    HighCadence,
    /// Pronounced forward torso lean.
    ForwardLean,
    /// Frontal-plane asymmetry (hip drop / valgus / crossover).
    FrontalForm,
    /// Return toward baseline.
    Recovery,
}

impl DemoPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Steady => "steady",
            Self::Overstride => "overstride",
            Self::HighCadence => "high-cadence",
            Self::ForwardLean => "forward-lean",
            Self::FrontalForm => "frontal-form",
            Self::Recovery => "recovery",
        }
    }
}

const CYCLE_SECS: f64 = 70.0;

/// Reel timeline: `(start_secs, phase)` within one cycle.
const SEGMENTS: [(f64, DemoPhase); 6] = [
    (0.0, DemoPhase::Steady),
    (12.0, DemoPhase::Overstride),
    (24.0, DemoPhase::HighCadence),
    (34.0, DemoPhase::ForwardLean),
    (44.0, DemoPhase::FrontalForm),
    (58.0, DemoPhase::Recovery),
];

/// Cross-fade time between scenario parameters.
const BLEND_SECS: f64 = 1.5;

fn segment_index(t: f64) -> usize {
    let u = t.rem_euclid(CYCLE_SECS);
    SEGMENTS
        .iter()
        .rposition(|&(start, _)| u >= start)
        .unwrap_or(0)
}

/// Resolve the active demo phase from elapsed time (loops forever).
pub fn phase_at(t: f64) -> DemoPhase {
    SEGMENTS[segment_index(t)].1
}

fn segment_end(i: usize) -> f64 {
    SEGMENTS.get(i + 1).map_or(CYCLE_SECS, |s| s.0)
}

/// Leg cycle angle (radians) integrated over each segment's stride rate, so
/// cadence changes do not make the legs jump at phase boundaries.
fn gait_angle(t: f64) -> f64 {
    let per_loop: f64 = (0..SEGMENTS.len())
        .map(|i| (segment_end(i) - SEGMENTS[i].0) * params_for(SEGMENTS[i].1).stride_hz)
        .sum();
    let loops = (t / CYCLE_SECS).floor();
    let u = t - loops * CYCLE_SECS;
    let mut cycles = loops * per_loop;
    for (i, &(start, phase)) in SEGMENTS.iter().enumerate() {
        if u <= start {
            break;
        }
        cycles += (u.min(segment_end(i)) - start) * params_for(phase).stride_hz;
    }
    cycles * std::f64::consts::TAU
}

/// Scenario parameters at `t`, eased in from the previous segment.
fn params_at(t: f64) -> GaitParams {
    let i = segment_index(t);
    let cur = params_for(SEGMENTS[i].1);
    let since = t.rem_euclid(CYCLE_SECS) - SEGMENTS[i].0;
    if since >= BLEND_SECS {
        return cur;
    }
    let prev = params_for(SEGMENTS[(i + SEGMENTS.len() - 1) % SEGMENTS.len()].1);
    let x = (since / BLEND_SECS) as f32;
    prev.lerp(cur, x * x * (3.0 - 2.0 * x))
}

#[derive(Debug, Clone, Copy)]
struct GaitParams {
    /// Strides per second for one foot (~ cadence_spm / 120).
    stride_hz: f64,
    torso_lean_deg: f32,
    overstride_px: f32,
    hip_drop_px: f32,
    knee_valgus_px: f32,
    /// Fraction of hip half-width the ankle moves toward the midline (>1 = crossover).
    crossover: f32,
    bounce: f32,
}

impl GaitParams {
    fn lerp(self, to: Self, k: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * k;
        Self {
            stride_hz: self.stride_hz + (to.stride_hz - self.stride_hz) * k as f64,
            torso_lean_deg: mix(self.torso_lean_deg, to.torso_lean_deg),
            overstride_px: mix(self.overstride_px, to.overstride_px),
            hip_drop_px: mix(self.hip_drop_px, to.hip_drop_px),
            knee_valgus_px: mix(self.knee_valgus_px, to.knee_valgus_px),
            crossover: mix(self.crossover, to.crossover),
            bounce: mix(self.bounce, to.bounce),
        }
    }
}

fn params_for(phase: DemoPhase) -> GaitParams {
    match phase {
        DemoPhase::Steady => GaitParams {
            stride_hz: 175.0 / 120.0,
            torso_lean_deg: 7.0,
            overstride_px: 8.0,
            hip_drop_px: 2.0,
            knee_valgus_px: 1.0,
            crossover: 0.4,
            bounce: 0.018,
        },
        DemoPhase::Overstride => GaitParams {
            stride_hz: 168.0 / 120.0,
            torso_lean_deg: 5.0,
            overstride_px: 58.0,
            hip_drop_px: 3.0,
            knee_valgus_px: 2.0,
            crossover: 0.45,
            bounce: 0.02,
        },
        DemoPhase::HighCadence => GaitParams {
            stride_hz: 192.0 / 120.0,
            torso_lean_deg: 8.0,
            overstride_px: 4.0,
            hip_drop_px: 2.0,
            knee_valgus_px: 1.0,
            crossover: 0.4,
            bounce: 0.014,
        },
        DemoPhase::ForwardLean => GaitParams {
            stride_hz: 178.0 / 120.0,
            torso_lean_deg: 16.0,
            overstride_px: 10.0,
            hip_drop_px: 3.0,
            knee_valgus_px: 2.0,
            crossover: 0.45,
            bounce: 0.02,
        },
        DemoPhase::FrontalForm => GaitParams {
            stride_hz: 172.0 / 120.0,
            torso_lean_deg: 6.0,
            overstride_px: 12.0,
            hip_drop_px: 18.0,
            knee_valgus_px: 28.0,
            crossover: 1.2,
            bounce: 0.022,
        },
        DemoPhase::Recovery => GaitParams {
            stride_hz: 174.0 / 120.0,
            torso_lean_deg: 6.5,
            overstride_px: 9.0,
            hip_drop_px: 4.0,
            knee_valgus_px: 3.0,
            crossover: 0.5,
            bounce: 0.017,
        },
    }
}

/// BlazePose-compatible landmarks for the demo runner at time `t`.
pub fn landmarks(t: f64, view: CameraView, width: f32, height: f32) -> Vec<Keypoint> {
    let p = params_at(t);
    let phase = gait_angle(t);
    match view {
        CameraView::Side => landmarks_side(phase, width, height, p),
        CameraView::Front | CameraView::Back => landmarks_frontal(phase, view, width, height, p),
    }
}

fn landmarks_side(phase: f64, w: f32, h: f32, p: GaitParams) -> Vec<Keypoint> {
    let mut lm = blank();
    let bounce = (p.bounce * (phase * 2.0).sin() as f32) * h;

    // Facing +X (right). Slight bob of the whole figure.
    let cx = w * 0.48;
    let hip_y = h * 0.42 + bounce;
    let lean_rad = p.torso_lean_deg.to_radians();
    // Shoulder sits ahead (+X) and above hip for forward lean.
    let torso_len = h * 0.20;
    let shoulder_x = cx + lean_rad.sin() * torso_len;
    let shoulder_y = hip_y - lean_rad.cos() * torso_len;
    let nose_x = shoulder_x + 10.0;
    let nose_y = shoulder_y - h * 0.06;

    set(&mut lm, Landmark::Nose, nose_x, nose_y, 0.95);
    set(
        &mut lm,
        Landmark::LeftShoulder,
        shoulder_x - 6.0,
        shoulder_y,
        0.95,
    );
    set(
        &mut lm,
        Landmark::RightShoulder,
        shoulder_x + 6.0,
        shoulder_y + 2.0,
        0.95,
    );
    set(&mut lm, Landmark::LeftHip, cx - 8.0, hip_y, 0.95);
    set(&mut lm, Landmark::RightHip, cx + 8.0, hip_y + 2.0, 0.95);

    // Left / right legs 180° out of phase.
    let reach = p.overstride_px * h / 720.0;
    place_leg_side(&mut lm, true, cx - 8.0, hip_y, phase, reach, h);
    place_leg_side(
        &mut lm,
        false,
        cx + 8.0,
        hip_y + 2.0,
        phase + std::f64::consts::PI,
        reach,
        h,
    );

    lm
}

/// Fraction of the leg cycle spent on the ground.
const STANCE_FRACTION: f64 = 0.38;

/// Side-view leg for a runner facing +X: the foot lands ahead of the hip
/// (`reach`, which is where overstride shows), is carried back by the belt
/// while planted, then lifts and swings through. The knee comes from 2-link
/// IK, so a long reach also straightens it — as in real overstriding.
fn place_leg_side(
    lm: &mut [Keypoint],
    left: bool,
    hip_x: f32,
    hip_y: f32,
    phase: f64,
    reach: f32,
    h: f32,
) {
    let u = (phase / std::f64::consts::TAU).rem_euclid(1.0);
    let ground_y = h * 0.80;
    let lift = h * 0.10;
    let back = h * 0.12;

    let (dx, ankle_y) = if u < STANCE_FRACTION {
        let s = (u / STANCE_FRACTION) as f32;
        (reach + (-back - reach) * s, ground_y)
    } else {
        let s = ((u - STANCE_FRACTION) / (1.0 - STANCE_FRACTION)) as f32;
        let ease = (1.0 - (std::f32::consts::PI * s).cos()) * 0.5;
        (
            -back + (reach + back) * ease,
            ground_y - lift * (std::f32::consts::PI * s).sin(),
        )
    };
    let ankle_x = hip_x + dx;

    // Equal thigh / shank; knee bends forward (+X).
    let seg = h * 0.19;
    let to_ankle = glam::Vec2::new(ankle_x - hip_x, ankle_y - hip_y);
    let d = to_ankle.length().clamp(1.0, 2.0 * seg);
    let dir = to_ankle / to_ankle.length().max(1.0);
    let along = d * 0.5;
    let out = (seg * seg - along * along).max(0.0).sqrt();
    // Perpendicular pointing forward for a downward leg.
    let normal = glam::Vec2::new(-dir.y, dir.x) * -1.0;
    let knee_pos = glam::Vec2::new(hip_x, hip_y) + dir * along + normal * out;

    let (knee, ankle, heel, toe) = if left {
        (
            Landmark::LeftKnee,
            Landmark::LeftAnkle,
            Landmark::LeftHeel,
            Landmark::LeftFootIndex,
        )
    } else {
        (
            Landmark::RightKnee,
            Landmark::RightAnkle,
            Landmark::RightHeel,
            Landmark::RightFootIndex,
        )
    };

    set(lm, knee, knee_pos.x, knee_pos.y, 0.92);
    set(lm, ankle, ankle_x, ankle_y, 0.92);
    set(lm, heel, ankle_x - 8.0, ankle_y + 4.0, 0.88);
    set(lm, toe, ankle_x + 14.0, ankle_y + 2.0, 0.88);
}

fn landmarks_frontal(phase: f64, view: CameraView, w: f32, h: f32, p: GaitParams) -> Vec<Keypoint> {
    let mut lm = blank();
    let bounce = (p.bounce * (phase * 2.0).sin() as f32) * h;
    let cx = w * 0.50;
    let hip_y = h * 0.42 + bounce;
    let shoulder_y = hip_y - h * 0.20;
    let nose_y = shoulder_y - h * 0.06;

    // Facing the camera, the runner's left side appears on image right (+X);
    // from behind it appears on image left.
    let sign = if view == CameraView::Front {
        1.0_f32
    } else {
        -1.0
    };

    let hip_half = w * 0.055;
    let shoulder_half = w * 0.07;
    // Right hip drops (larger Y) during FrontalForm.
    let drop = p.hip_drop_px;

    set(&mut lm, Landmark::Nose, cx, nose_y, 0.95);
    set(
        &mut lm,
        Landmark::LeftShoulder,
        cx + sign * shoulder_half,
        shoulder_y + drop * 0.15,
        0.95,
    );
    set(
        &mut lm,
        Landmark::RightShoulder,
        cx - sign * shoulder_half,
        shoulder_y + drop * 0.45,
        0.95,
    );
    set(
        &mut lm,
        Landmark::LeftHip,
        cx + sign * hip_half,
        hip_y,
        0.95,
    );
    set(
        &mut lm,
        Landmark::RightHip,
        cx - sign * hip_half,
        hip_y + drop,
        0.95,
    );

    place_leg_frontal(
        &mut lm,
        true,
        cx + sign * hip_half,
        hip_y,
        phase,
        -sign * hip_half,
        p,
        h,
    );
    place_leg_frontal(
        &mut lm,
        false,
        cx - sign * hip_half,
        hip_y + drop,
        phase + std::f64::consts::PI,
        sign * hip_half,
        p,
        h,
    );

    lm
}

#[allow(clippy::too_many_arguments)]
fn place_leg_frontal(
    lm: &mut [Keypoint],
    left: bool,
    hip_x: f32,
    hip_y: f32,
    phase: f64,
    to_midline: f32,
    p: GaitParams,
    h: f32,
) {
    let swing = phase.sin() as f32;
    let lift = ((swing + 1.0) * 0.5) * h * 0.06;
    let toward = to_midline.signum();
    // Narrow / crossover step: ankle travels a fraction of the way to the midline (>1 = crosses).
    let ankle_x = hip_x + to_midline * p.crossover;
    let ankle_y = hip_y + h * 0.32 - lift;
    // Valgus: knee collapses medially off the hip → ankle line.
    let knee_y = hip_y + h * 0.16 - lift * 0.3;
    let knee_x = (hip_x + ankle_x) * 0.5 + toward * p.knee_valgus_px;

    let (knee, ankle, heel, toe) = if left {
        (
            Landmark::LeftKnee,
            Landmark::LeftAnkle,
            Landmark::LeftHeel,
            Landmark::LeftFootIndex,
        )
    } else {
        (
            Landmark::RightKnee,
            Landmark::RightAnkle,
            Landmark::RightHeel,
            Landmark::RightFootIndex,
        )
    };

    set(lm, knee, knee_x, knee_y, 0.92);
    set(lm, ankle, ankle_x, ankle_y, 0.92);
    set(lm, heel, ankle_x - 3.0, ankle_y + 5.0, 0.88);
    set(lm, toe, ankle_x + 3.0, ankle_y + 5.0, 0.88);
}

fn blank() -> Vec<Keypoint> {
    vec![Keypoint::new(0.0, 0.0, 0.0); 33]
}

fn set(landmarks: &mut [Keypoint], id: Landmark, x: f32, y: f32, conf: f32) {
    landmarks[id as usize] = Keypoint::new(x, y, conf);
}

/// RGB8 frame with treadmill lane + stick figure matching `landmarks()`.
pub fn render_frame(t: f64, view: CameraView, width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut canvas = Canvas {
        buf: vec![0u8; w * h * 3],
        w,
        h,
    };

    // Deep slate background with subtle vertical gradient.
    for y in 0..h {
        let g = 18u8.saturating_add((y * 10 / h.max(1)) as u8);
        canvas.fill_rect(0, y, w, 1, [g, g.saturating_add(4), g.saturating_add(10)]);
    }

    // Ground / treadmill belt.
    let ground_y = (h as f32 * 0.82) as usize;
    canvas.fill_rect(0, ground_y, w, h - ground_y, [30, 36, 48]);
    // Belt stripes scrolling with time.
    let scroll = ((t * 180.0) as isize).rem_euclid(80) as usize;
    for x in (scroll..w).step_by(80) {
        canvas.fill_rect(x, ground_y + 4, 28, 6, [45, 55, 72]);
    }

    // Phase color chip (top-left) — useful when recording without reading logs.
    let chip = match phase_at(t) {
        DemoPhase::Steady => [34, 211, 238],
        DemoPhase::Overstride => [248, 113, 113],
        DemoPhase::HighCadence => [74, 222, 128],
        DemoPhase::ForwardLean => [251, 191, 36],
        DemoPhase::FrontalForm => [167, 139, 250],
        DemoPhase::Recovery => [148, 163, 184],
    };
    canvas.fill_rect(24, 24, 120, 14, chip);
    // Second chip encodes view.
    let view_chip = match view {
        CameraView::Side => [34, 211, 238],
        CameraView::Front => [74, 222, 128],
        CameraView::Back => [251, 191, 36],
    };
    canvas.fill_rect(24, 44, 64, 10, view_chip);

    let lm = landmarks(t, view, width as f32, height as f32);
    canvas.draw_skeleton(&lm);

    canvas.buf
}

const BONES: &[(Landmark, Landmark)] = &[
    (Landmark::LeftShoulder, Landmark::RightShoulder),
    (Landmark::LeftShoulder, Landmark::LeftHip),
    (Landmark::RightShoulder, Landmark::RightHip),
    (Landmark::LeftHip, Landmark::RightHip),
    (Landmark::LeftShoulder, Landmark::Nose),
    (Landmark::RightShoulder, Landmark::Nose),
    (Landmark::LeftHip, Landmark::LeftKnee),
    (Landmark::LeftKnee, Landmark::LeftAnkle),
    (Landmark::LeftAnkle, Landmark::LeftHeel),
    (Landmark::LeftAnkle, Landmark::LeftFootIndex),
    (Landmark::RightHip, Landmark::RightKnee),
    (Landmark::RightKnee, Landmark::RightAnkle),
    (Landmark::RightAnkle, Landmark::RightHeel),
    (Landmark::RightAnkle, Landmark::RightFootIndex),
];

/// Minimal RGB8 raster for the synthetic camera.
struct Canvas {
    buf: Vec<u8>,
    w: usize,
    h: usize,
}

impl Canvas {
    fn put(&mut self, x: isize, y: isize, rgb: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = (y as usize * self.w + x as usize) * 3;
            self.buf[i..i + 3].copy_from_slice(&rgb);
        }
    }

    fn fill_rect(&mut self, x: usize, y: usize, rw: usize, rh: usize, rgb: [u8; 3]) {
        for yy in y..(y + rh).min(self.h) {
            for xx in x..(x + rw).min(self.w) {
                self.put(xx as isize, yy as isize, rgb);
            }
        }
    }

    fn paint_dot(&mut self, cx: f32, cy: f32, radius: isize, rgb: [u8; 3]) {
        let (cx, cy) = (cx as isize, cy as isize);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= radius * radius {
                    self.put(cx + dx, cy + dy, rgb);
                }
            }
        }
    }

    /// Bresenham line, thickened vertically by `thickness` px each side.
    fn draw_line(&mut self, from: (f32, f32), to: (f32, f32), rgb: [u8; 3], thickness: isize) {
        let (mut x0, mut y0) = (from.0 as isize, from.1 as isize);
        let (x1, y1) = (to.0 as isize, to.1 as isize);
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            for t in -thickness..=thickness {
                self.put(x0, y0 + t, rgb);
            }
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    fn draw_skeleton(&mut self, lm: &[Keypoint]) {
        let bone = [34, 211, 238];
        let joint = [74, 222, 128];
        for &(a, b) in BONES {
            let (ka, kb) = (lm[a as usize], lm[b as usize]);
            if ka.confidence >= 0.3 && kb.confidence >= 0.3 {
                self.draw_line((ka.x, ka.y), (kb.x, kb.y), bone, 3);
            }
        }
        for id in [
            Landmark::Nose,
            Landmark::LeftShoulder,
            Landmark::RightShoulder,
            Landmark::LeftHip,
            Landmark::RightHip,
            Landmark::LeftKnee,
            Landmark::RightKnee,
            Landmark::LeftAnkle,
            Landmark::RightAnkle,
        ] {
            let k = lm[id as usize];
            if k.confidence >= 0.3 {
                self.paint_dot(k.x, k.y, 5, joint);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_cycles() {
        assert_eq!(phase_at(0.0), DemoPhase::Steady);
        assert_eq!(phase_at(15.0), DemoPhase::Overstride);
        assert_eq!(phase_at(70.0), DemoPhase::Steady);
    }

    #[test]
    fn landmarks_have_visible_hips() {
        let lm = landmarks(1.0, CameraView::Side, 1280.0, 720.0);
        assert!(lm[Landmark::LeftHip as usize].confidence > 0.5);
        assert!(lm[Landmark::RightAnkle as usize].confidence > 0.5);
        let front = landmarks(40.0, CameraView::Front, 1280.0, 720.0);
        assert!(front[Landmark::RightHip as usize].y > front[Landmark::LeftHip as usize].y);
    }

    /// Feed a demo window through the same filter + tracker as the live pipeline.
    fn run_demo(view: CameraView, from: f64, to: f64) -> Vec<crate::biomechanics::GaitMetrics> {
        use crate::biomechanics::{GaitTracker, PoseFrame};
        use crate::calibration::{Calibration, Facing};
        use crate::filter::{LandmarkFilter, OneEuroParams};

        let fps = 60.0;
        let mut tracker = GaitTracker::new(5.0);
        let mut filter = LandmarkFilter::new(OneEuroParams::default());
        let mut cal = Calibration::new(Facing::Auto, Some(175.0));
        let mut out = Vec::new();
        let mut i = 0u64;
        loop {
            let t = from + i as f64 / fps;
            if t >= to {
                break;
            }
            let mut pose = PoseFrame {
                frame_index: i,
                timestamp_secs: t,
                landmarks: landmarks(t, view, 1280.0, 720.0),
                roi: None,
                pose_presence: 1.0,
                person_detected: true,
            };
            filter.apply(&mut pose);
            cal.update(&pose);
            out.push(tracker.update(&pose, Some(&cal), view));
            i += 1;
        }
        out
    }

    #[test]
    fn demo_cadence_matches_script() {
        for &(start, phase) in &SEGMENTS {
            let end = segment_end(SEGMENTS.iter().position(|s| s.1 == phase).unwrap());
            let m = run_demo(CameraView::Side, start, end);
            let target = params_for(phase).stride_hz * 120.0;
            let got = m.last().unwrap().cadence_spm.expect("cadence") as f64;
            assert!(
                (got - target).abs() < 4.0,
                "{}: cadence {got:.1} vs {target:.1}",
                phase.label()
            );
        }
    }

    #[test]
    fn demo_side_phases_show_their_cue() {
        let stats = |from, to| {
            run_demo(CameraView::Side, from, to)
                .last()
                .unwrap()
                .contact_stats
                .clone()
                .expect("contact stats")
        };
        let lean = |from, to| {
            let m = run_demo(CameraView::Side, from, to);
            m.last().unwrap().torso_lean_deg.unwrap()
        };
        let steady = stats(0.0, 12.0);
        let over = stats(12.0, 24.0);
        assert!(
            over.overstride_ratio.unwrap() > steady.overstride_ratio.unwrap() + 0.05,
            "overstride {over:?} vs steady {steady:?}"
        );
        assert!(over.overstride_cm.unwrap() > 5.0, "{over:?}");
        // Dashboard bands: steady is "optimal", overstride is "high risk".
        assert!(
            (0.0..0.08).contains(&steady.overstride_ratio.unwrap()),
            "{steady:?}"
        );
        assert!(over.overstride_ratio.unwrap() > 0.15, "{over:?}");
        assert!(
            (12.0..=25.0).contains(&steady.knee_flexion_deg.unwrap()),
            "{steady:?}"
        );
        assert!(
            over.knee_flexion_deg.unwrap() < steady.knee_flexion_deg.unwrap(),
            "{over:?}"
        );
        assert!(lean(34.0, 44.0) > 12.0);
        assert!(lean(0.0, 12.0) < 10.0);
    }

    #[test]
    fn demo_frontal_form_reads_the_same_from_front_and_back() {
        for view in [CameraView::Front, CameraView::Back] {
            let form = run_demo(view, 44.0, 58.0);
            let m = form.last().unwrap();
            assert!(
                m.hip_drop_deg.unwrap() > 4.0,
                "{view:?} hip drop {:?}",
                m.hip_drop_deg
            );
            for v in [m.left_knee_valgus_deg, m.right_knee_valgus_deg] {
                assert!(v.unwrap() > 3.0, "{view:?} valgus {v:?}");
            }
            for c in [m.left_crossover_px, m.right_crossover_px] {
                assert!(c.unwrap() > 0.0, "{view:?} crossover {c:?}");
            }
            assert!(m.left_crossover_cm.is_some());

            let steady = run_demo(view, 2.0, 10.0);
            let s = steady.last().unwrap();
            assert!(
                s.left_crossover_px.unwrap() < 0.0,
                "{view:?} steady crossover"
            );
            assert!(
                s.left_knee_valgus_deg.unwrap().abs() < 3.0,
                "{view:?} steady valgus"
            );
        }
    }

    #[test]
    fn legs_move_continuously_across_phase_boundaries() {
        for &(start, _) in &SEGMENTS[1..] {
            let before = landmarks(start - 1e-3, CameraView::Side, 1280.0, 720.0);
            let after = landmarks(start + 1e-3, CameraView::Side, 1280.0, 720.0);
            for id in [
                Landmark::LeftAnkle,
                Landmark::RightAnkle,
                Landmark::LeftKnee,
            ] {
                let (a, b) = (before[id as usize], after[id as usize]);
                let jump = (a.x - b.x).hypot(a.y - b.y);
                assert!(jump < 2.0, "{id:?} jumps {jump:.1}px at t={start}");
            }
        }
    }

    #[test]
    fn render_frame_size() {
        let buf = render_frame(0.5, CameraView::Side, 320, 180);
        assert_eq!(buf.len(), 320 * 180 * 3);
    }
}
