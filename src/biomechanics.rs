//! Pure biomechanical calculations for running gait analysis.
//!
//! All functions operate on 2D keypoints in image space (origin top-left,
//! Y increasing downward). Angles are returned in degrees.
//!
//! - **Side** view: sagittal metrics (knee flexion, torso lean, overstride).
//! - **Front / back** view: frontal-plane metrics (hip drop, knee valgus, crossover).

use crate::view::CameraView;
use glam::Vec2;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// MediaPipe BlazePose-style landmark indices used by open-gait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
#[repr(usize)]
pub enum Landmark {
    Nose = 0,
    LeftShoulder = 11,
    RightShoulder = 12,
    LeftElbow = 13,
    RightElbow = 14,
    LeftWrist = 15,
    RightWrist = 16,
    LeftHip = 23,
    RightHip = 24,
    LeftKnee = 25,
    RightKnee = 26,
    LeftAnkle = 27,
    RightAnkle = 28,
    LeftHeel = 29,
    RightHeel = 30,
    LeftFootIndex = 31,
    RightFootIndex = 32,
}

/// Which side of the body a metric applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Left,
    Right,
}

/// A single 2D keypoint with optional confidence.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

impl Keypoint {
    pub fn new(x: f32, y: f32, confidence: f32) -> Self {
        Self { x, y, confidence }
    }

    pub fn as_vec2(&self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    pub fn is_visible(&self, threshold: f32) -> bool {
        self.confidence >= threshold
    }
}

/// Full pose frame: 33 BlazePose-compatible landmarks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseFrame {
    /// Monotonic frame index from the capture pipeline.
    pub frame_index: u64,
    /// Capture timestamp in seconds (monotonic clock).
    pub timestamp_secs: f64,
    /// Exactly 33 landmarks when present; empty if inference failed.
    pub landmarks: Vec<Keypoint>,
    /// Active detector / tracking ROI (oriented square), if available.
    pub roi: Option<DetectorRoi>,
    /// Model pose-presence score in \[0, 1\] (1.0 for synthetic).
    #[serde(default = "default_presence")]
    pub pose_presence: f32,
    /// True when torso + at least one supporting leg look reliable enough for gait.
    #[serde(default = "default_true")]
    pub person_detected: bool,
}

fn default_presence() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Oriented person ROI used for landmark cropping (debug overlay).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DetectorRoi {
    pub cx: f32,
    pub cy: f32,
    /// Side length of the square ROI in pixels.
    pub size: f32,
    /// Rotation in radians (0 = upright).
    pub angle_rad: f32,
}

impl PoseFrame {
    pub fn get(&self, landmark: Landmark) -> Option<&Keypoint> {
        self.landmarks.get(landmark as usize)
    }

    pub fn hip(&self, side: Side) -> Option<&Keypoint> {
        match side {
            Side::Left => self.get(Landmark::LeftHip),
            Side::Right => self.get(Landmark::RightHip),
        }
    }

    pub fn knee(&self, side: Side) -> Option<&Keypoint> {
        match side {
            Side::Left => self.get(Landmark::LeftKnee),
            Side::Right => self.get(Landmark::RightKnee),
        }
    }

    pub fn ankle(&self, side: Side) -> Option<&Keypoint> {
        match side {
            Side::Left => self.get(Landmark::LeftAnkle),
            Side::Right => self.get(Landmark::RightAnkle),
        }
    }

    pub fn shoulder(&self, side: Side) -> Option<&Keypoint> {
        match side {
            Side::Left => self.get(Landmark::LeftShoulder),
            Side::Right => self.get(Landmark::RightShoulder),
        }
    }

    /// Midpoint between left and right hips (proxy for pelvis / body height reference).
    pub fn mid_hip(&self) -> Option<Vec2> {
        let l = self.hip(Side::Left)?;
        let r = self.hip(Side::Right)?;
        Some((l.as_vec2() + r.as_vec2()) * 0.5)
    }

    /// Midpoint between left and right shoulders.
    pub fn mid_shoulder(&self) -> Option<Vec2> {
        let l = self.shoulder(Side::Left)?;
        let r = self.shoulder(Side::Right)?;
        Some((l.as_vec2() + r.as_vec2()) * 0.5)
    }
}

/// Minimum landmark confidence for "visible enough for gait".
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub const PERSON_LANDMARK_CONF: f32 = 0.45;
/// BlazePose pose-presence gate (model scalar).
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub const PERSON_PRESENCE_THRESH: f32 = 0.55;

/// Decide whether a pose is trustworthy enough to drive biomechanics.
///
/// Requires a torso (hips + shoulders) and at least one lower-limb chain
/// (hip–knee–ankle). Arms are not required for the gate, but they expand the
/// tracking ROI when visible so swinging wrists are not cropped.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub fn assess_person_quality(landmarks: &[Keypoint], pose_presence: f32) -> bool {
    if pose_presence < PERSON_PRESENCE_THRESH {
        return false;
    }
    if landmarks.len() < 33 {
        return false;
    }
    let conf = PERSON_LANDMARK_CONF;
    let visible = |id: Landmark| {
        landmarks
            .get(id as usize)
            .is_some_and(|k| k.is_visible(conf))
    };

    let torso = visible(Landmark::LeftHip)
        && visible(Landmark::RightHip)
        && visible(Landmark::LeftShoulder)
        && visible(Landmark::RightShoulder);

    let left_leg =
        visible(Landmark::LeftHip) && visible(Landmark::LeftKnee) && visible(Landmark::LeftAnkle);
    let right_leg = visible(Landmark::RightHip)
        && visible(Landmark::RightKnee)
        && visible(Landmark::RightAnkle);

    torso && (left_leg || right_leg)
}

/// Per-frame biomechanical metrics emitted to the dashboard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaitMetrics {
    pub frame_index: u64,
    pub timestamp_secs: f64,
    /// Active camera viewpoint used for this sample.
    pub view: CameraView,
    /// Whether the person passed the detection / landmark quality gate.
    pub person_detected: bool,
    /// Raw pose-presence score from the landmark model (1.0 in demo mode).
    pub pose_presence: f32,
    // --- Sagittal (side) ---
    /// Interior Hip → Knee → Ankle angle (180° = straight leg).
    pub left_knee_flexion_deg: Option<f32>,
    pub right_knee_flexion_deg: Option<f32>,
    pub torso_lean_deg: Option<f32>,
    pub left_overstride: Option<OverstrideSample>,
    pub right_overstride: Option<OverstrideSample>,
    // --- Frontal (front / back) ---
    /// Pelvic obliquity in degrees. Positive = right hip lower than left.
    pub hip_drop_deg: Option<f32>,
    /// Shoulder line tilt. Positive = right shoulder lower than left.
    pub shoulder_drop_deg: Option<f32>,
    /// Trunk lean in the frontal plane vs vertical. Positive = lean toward +X.
    pub trunk_lateral_lean_deg: Option<f32>,
    /// Knee medial collapse (valgus). Positive = knee toward midline.
    pub left_knee_valgus_deg: Option<f32>,
    pub right_knee_valgus_deg: Option<f32>,
    /// Ankle X relative to mid-pelvis; positive = crossed past the midline.
    pub left_crossover_px: Option<f32>,
    pub right_crossover_px: Option<f32>,
    /// Same as `*_crossover_px` in centimetres when height calibration is set.
    pub left_crossover_cm: Option<f32>,
    pub right_crossover_cm: Option<f32>,
    // --- Shared ---
    pub cadence_spm: Option<f32>,
    pub left_foot_strike: bool,
    pub right_foot_strike: bool,
    /// Rolling averages over recent initial contacts (side view). Holds steady
    /// between strikes, unlike the per-frame `*_overstride` samples.
    pub contact_stats: Option<ContactStats>,
    /// Landmark snapshot for skeleton overlay (may be empty).
    pub landmarks: Vec<Keypoint>,
    /// Detector / tracking ROI for debug overlay.
    pub roi: Option<DetectorRoi>,
}

/// Foot placement measured at initial contact (touchdown frame).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverstrideSample {
    /// Horizontal ankle−hip delta in pixels (image X). Positive = ankle ahead of hip in +X.
    pub ankle_hip_delta_x: f32,
    /// Signed ahead-of-COM distance in running direction (px).
    pub ahead_px: f32,
    /// Same as `ahead_px` in centimetres when calibration height is set.
    pub ahead_cm: Option<f32>,
    /// `ahead_px` / hip-to-ankle vertical span. Positive = foot lands ahead of the hip.
    pub overstride_ratio: f32,
    /// Knee flexion from straight at touchdown (0° = fully extended).
    pub knee_flexion_deg: Option<f32>,
}

/// Rolling summary of the most recent initial contacts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContactStats {
    /// Contacts (both feet) contributing to the averages.
    pub contacts: usize,
    /// Mean knee flexion from straight at initial contact (0° = fully extended).
    pub knee_flexion_deg: Option<f32>,
    pub overstride_px: Option<f32>,
    pub overstride_cm: Option<f32>,
    pub overstride_ratio: Option<f32>,
    /// Timestamp of the latest contact.
    pub last_contact_secs: f64,
}

/// Contacts averaged into [`ContactStats`].
const CONTACT_STATS_LEN: usize = 8;
/// Minimum gap between strikes of the same foot (≈ 200 SPM ceiling).
const STRIKE_REFRACTORY_SECS: f64 = 0.3;
/// Downward ankle speed (leg lengths / s) that arms the contact detector.
const STRIKE_ARM_SPEED: f32 = 0.4;
/// Contact fires once downward speed drops below this fraction of the peak descent.
const STRIKE_STOP_FRACTION: f32 = 0.25;
/// At contact the ankle must sit in the lowest part of its recent vertical range.
const STRIKE_LOW_FRACTION: f32 = 0.6;
/// Minimum recent vertical ankle travel (leg lengths) to count as running.
const STRIKE_MIN_TRAVEL: f32 = 0.08;
/// Ankle history used for the vertical range check.
const ANKLE_RANGE_SECS: f64 = 1.5;
/// Ankle confidence required for strike detection.
const STRIKE_ANKLE_CONF: f32 = 0.5;

/// How far back a confirmed contact may be re-timed to the actual touchdown.
const CONTACT_LOOKBACK_SECS: f64 = 0.15;
/// Ankle within this fraction of leg length of its landed height counts as touched down.
const CONTACT_GROUND_TOL: f32 = 0.03;

/// One leg's joints at a given frame, kept so a contact can be measured at
/// the touchdown frame rather than the (later) frame that confirms it.
#[derive(Debug, Clone, Copy)]
struct LegSnapshot {
    t: f64,
    hip: Option<Vec2>,
    knee: Option<Vec2>,
    ankle: Vec2,
}

impl LegSnapshot {
    fn capture(pose: &PoseFrame, side: Side, ankle: Vec2, conf: f32) -> Self {
        let joint = |k: Option<&Keypoint>| k.filter(|k| k.is_visible(conf)).map(|k| k.as_vec2());
        Self {
            t: pose.timestamp_secs,
            hip: joint(pose.hip(side)),
            knee: joint(pose.knee(side)),
            ankle,
        }
    }

    /// Knee flexion from straight (180° − interior Hip → Knee → Ankle angle).
    fn knee_flexion_deg(&self) -> Option<f32> {
        Some((180.0 - angle_degrees(self.hip?, self.knee?, self.ankle)).max(0.0))
    }
}

/// Per-foot initial-contact detector.
///
/// Contact = end of the late-swing descent: the ankle was moving down at a
/// meaningful speed and has (nearly) stopped while low in its recent range.
/// This fires for a planted foot (velocity → 0) as well as for a bouncing
/// one, and speeds are normalised by leg length so it is resolution-independent.
/// Confirmation trails touchdown by a few frames, so the contact is re-timed
/// to the first recent frame where the ankle had already landed.
#[derive(Debug, Default)]
struct FootTracker {
    smooth_y: Option<f32>,
    last_t: Option<f64>,
    armed: bool,
    peak_down_speed: f32,
    last_strike: Option<f64>,
    history: VecDeque<(f64, f32)>,
    recent: VecDeque<LegSnapshot>,
    strikes: Vec<f64>,
}

impl FootTracker {
    /// Forget motion state after a gap (occlusion / person lost); keeps strike history.
    fn reset_motion(&mut self) {
        self.smooth_y = None;
        self.last_t = None;
        self.armed = false;
        self.peak_down_speed = 0.0;
        self.history.clear();
        self.recent.clear();
    }

    /// Feed one frame; returns the touchdown snapshot when a contact is confirmed.
    fn update(&mut self, snap: LegSnapshot, leg_px: f32) -> Option<LegSnapshot> {
        let t = snap.t;
        self.recent.push_back(snap);
        while self
            .recent
            .front()
            .is_some_and(|s| s.t < t - CONTACT_LOOKBACK_SECS)
        {
            self.recent.pop_front();
        }

        // Light EMA on top of the One Euro filter to tame residual jitter.
        let y = match self.smooth_y {
            Some(prev) => prev + 0.5 * (snap.ankle.y - prev),
            None => snap.ankle.y,
        };
        let prev_y = self.smooth_y.replace(y);
        let prev_t = self.last_t.replace(t);
        self.history.push_back((t, y));
        while self
            .history
            .front()
            .is_some_and(|&(ts, _)| ts < t - ANKLE_RANGE_SECS)
        {
            self.history.pop_front();
        }

        let dt = (t - prev_t?) as f32;
        if dt <= 1e-6 {
            return None;
        }
        // Image Y grows downward: positive speed = ankle descending.
        let down_speed = (y - prev_y?) / dt / leg_px.max(1.0);

        if down_speed > STRIKE_ARM_SPEED {
            self.armed = true;
            self.peak_down_speed = self.peak_down_speed.max(down_speed);
            return None;
        }
        if !self.armed || down_speed > self.peak_down_speed * STRIKE_STOP_FRACTION {
            return None;
        }
        // Descent has stopped — contact candidate.
        self.armed = false;
        self.peak_down_speed = 0.0;

        let (lo, hi) = self
            .history
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &(_, yy)| {
                (lo.min(yy), hi.max(yy))
            });
        let travel = hi - lo;
        if travel < STRIKE_MIN_TRAVEL * leg_px || y < lo + STRIKE_LOW_FRACTION * travel {
            return None;
        }

        let landed_y = snap.ankle.y - CONTACT_GROUND_TOL * leg_px;
        let contact = self
            .recent
            .iter()
            .find(|s| s.ankle.y >= landed_y)
            .copied()
            .unwrap_or(snap);
        if self
            .last_strike
            .is_some_and(|s| contact.t - s < STRIKE_REFRACTORY_SECS)
        {
            return None;
        }
        self.last_strike = Some(contact.t);
        self.strikes.push(contact.t);
        Some(contact)
    }
}

#[derive(Debug, Clone, Copy)]
struct ContactSample {
    t: f64,
    knee_flexion_deg: Option<f32>,
    overstride: Option<(f32, Option<f32>, f32)>,
}

/// Rolling state for cadence, foot-strike detection, and contact stats.
#[derive(Debug, Default)]
pub struct GaitTracker {
    left: FootTracker,
    right: FootTracker,
    /// Smoothed hip→knee→ankle length in pixels (scale for strike detection).
    leg_px: Option<f32>,
    contacts: VecDeque<ContactSample>,
    window_secs: f64,
}

impl GaitTracker {
    pub fn new(window_secs: f64) -> Self {
        Self {
            window_secs,
            ..Default::default()
        }
    }

    fn foot(&mut self, side: Side) -> &mut FootTracker {
        match side {
            Side::Left => &mut self.left,
            Side::Right => &mut self.right,
        }
    }

    /// Update tracker with a new pose and return computed metrics.
    ///
    /// When `pose.person_detected` is false, strike history is not advanced and
    /// kinematic metrics are cleared (cadence holds the last rolling estimate).
    pub fn update(
        &mut self,
        pose: &PoseFrame,
        calibration: Option<&crate::calibration::Calibration>,
        view: CameraView,
    ) -> GaitMetrics {
        let t = pose.timestamp_secs;
        let mut m = GaitMetrics {
            frame_index: pose.frame_index,
            timestamp_secs: t,
            view,
            person_detected: pose.person_detected,
            pose_presence: pose.pose_presence,
            left_knee_flexion_deg: None,
            right_knee_flexion_deg: None,
            torso_lean_deg: None,
            left_overstride: None,
            right_overstride: None,
            hip_drop_deg: None,
            shoulder_drop_deg: None,
            trunk_lateral_lean_deg: None,
            left_knee_valgus_deg: None,
            right_knee_valgus_deg: None,
            left_crossover_px: None,
            right_crossover_px: None,
            left_crossover_cm: None,
            right_crossover_cm: None,
            cadence_spm: None,
            left_foot_strike: false,
            right_foot_strike: false,
            contact_stats: None,
            landmarks: pose.landmarks.clone(),
            roi: pose.roi,
        };

        if pose.person_detected {
            let conf = 0.3;
            m.left_knee_flexion_deg = knee_angle_deg(pose, Side::Left, conf);
            m.right_knee_flexion_deg = knee_angle_deg(pose, Side::Right, conf);

            if let Some(leg) = leg_length_px(pose, conf) {
                self.leg_px = Some(match self.leg_px {
                    Some(prev) => prev + 0.1 * (leg - prev),
                    None => leg,
                });
            }
            let left_contact = self.detect_strike(Side::Left, pose);
            let right_contact = self.detect_strike(Side::Right, pose);
            m.left_foot_strike = left_contact.is_some();
            m.right_foot_strike = right_contact.is_some();

            if view == CameraView::Side {
                m.torso_lean_deg = pose.mid_hip().zip(pose.mid_shoulder()).map(|(hip, sh)| {
                    let raw = torso_lean_degrees(hip, sh);
                    calibration.map_or(raw, |c| c.signed_torso_lean(raw))
                });
                if let Some(c) = left_contact {
                    m.left_overstride = compute_overstride(&c, calibration);
                    self.push_contact(&c, m.left_overstride.as_ref());
                }
                if let Some(c) = right_contact {
                    m.right_overstride = compute_overstride(&c, calibration);
                    self.push_contact(&c, m.right_overstride.as_ref());
                }
            } else {
                let f = compute_frontal_metrics(pose, conf);
                let cm = |px: Option<f32>| px.zip(calibration).and_then(|(p, c)| c.px_to_cm(p));
                m.hip_drop_deg = f.hip_drop_deg;
                m.shoulder_drop_deg = f.shoulder_drop_deg;
                m.trunk_lateral_lean_deg = f.trunk_lateral_lean_deg;
                m.left_knee_valgus_deg = f.left_knee_valgus_deg;
                m.right_knee_valgus_deg = f.right_knee_valgus_deg;
                m.left_crossover_px = f.left_crossover_px;
                m.right_crossover_px = f.right_crossover_px;
                m.left_crossover_cm = cm(f.left_crossover_px);
                m.right_crossover_cm = cm(f.right_crossover_px);
            }
        } else {
            self.left.reset_motion();
            self.right.reset_motion();
        }

        self.prune(t);
        m.cadence_spm =
            cadence_from_strikes(&self.left.strikes, &self.right.strikes, self.window_secs);
        if view == CameraView::Side {
            m.contact_stats = self.contact_stats();
        }
        m
    }

    fn detect_strike(&mut self, side: Side, pose: &PoseFrame) -> Option<LegSnapshot> {
        let ankle = pose.ankle(side).filter(|k| k.is_visible(STRIKE_ANKLE_CONF));
        let (Some(ankle), Some(leg_px)) = (ankle, self.leg_px) else {
            self.foot(side).reset_motion();
            return None;
        };
        let snap = LegSnapshot::capture(pose, side, ankle.as_vec2(), 0.3);
        self.foot(side).update(snap, leg_px)
    }

    fn push_contact(&mut self, contact: &LegSnapshot, over: Option<&OverstrideSample>) {
        self.contacts.push_back(ContactSample {
            t: contact.t,
            knee_flexion_deg: contact.knee_flexion_deg(),
            overstride: over.map(|o| (o.ahead_px, o.ahead_cm, o.overstride_ratio)),
        });
        while self.contacts.len() > CONTACT_STATS_LEN {
            self.contacts.pop_front();
        }
    }

    fn contact_stats(&self) -> Option<ContactStats> {
        let last = self.contacts.back()?;
        let over = || self.contacts.iter().filter_map(|c| c.overstride);
        Some(ContactStats {
            contacts: self.contacts.len(),
            knee_flexion_deg: mean(self.contacts.iter().filter_map(|c| c.knee_flexion_deg)),
            overstride_px: mean(over().map(|o| o.0)),
            overstride_cm: mean(over().filter_map(|o| o.1)),
            overstride_ratio: mean(over().map(|o| o.2)),
            last_contact_secs: last.t,
        })
    }

    fn prune(&mut self, now: f64) {
        let cutoff = now - self.window_secs;
        self.left.strikes.retain(|&t| t >= cutoff);
        self.right.strikes.retain(|&t| t >= cutoff);
        while self.contacts.front().is_some_and(|c| c.t < cutoff) {
            self.contacts.pop_front();
        }
    }
}

fn mean(values: impl Iterator<Item = f32>) -> Option<f32> {
    let (sum, n) = values.fold((0.0f32, 0u32), |(s, n), v| (s + v, n + 1));
    (n > 0).then(|| sum / n as f32)
}

fn knee_angle_deg(pose: &PoseFrame, side: Side, conf: f32) -> Option<f32> {
    let hip = pose.hip(side).filter(|k| k.is_visible(conf))?;
    let knee = pose.knee(side).filter(|k| k.is_visible(conf))?;
    let ankle = pose.ankle(side).filter(|k| k.is_visible(conf))?;
    Some(angle_degrees(
        hip.as_vec2(),
        knee.as_vec2(),
        ankle.as_vec2(),
    ))
}

/// Longest visible hip → knee → ankle chain in pixels (thigh + shank).
fn leg_length_px(pose: &PoseFrame, conf: f32) -> Option<f32> {
    [Side::Left, Side::Right]
        .into_iter()
        .filter_map(|side| {
            let hip = pose.hip(side).filter(|k| k.is_visible(conf))?.as_vec2();
            let knee = pose.knee(side).filter(|k| k.is_visible(conf))?.as_vec2();
            let ankle = pose.ankle(side).filter(|k| k.is_visible(conf))?.as_vec2();
            Some(hip.distance(knee) + knee.distance(ankle))
        })
        .filter(|&len| len > 1.0)
        .reduce(f32::max)
}

/// Angle at `vertex` formed by points `a → vertex → c`, in degrees `[0, 180]`.
///
/// Used for knee flexion: Hip → Knee → Ankle.
pub fn angle_degrees(a: Vec2, vertex: Vec2, c: Vec2) -> f32 {
    let v1 = a - vertex;
    let v2 = c - vertex;
    let len1 = v1.length();
    let len2 = v2.length();
    if len1 < 1e-6 || len2 < 1e-6 {
        return 0.0;
    }
    let cos = v1.dot(v2) / (len1 * len2);
    cos.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Angle between a vertical reference (straight up in image space = −Y)
/// and the Hip → Shoulder vector, signed positive when the shoulder is
/// toward +X. Sagittal torso lean in side view, lateral trunk lean in
/// front / back view.
pub fn torso_lean_degrees(hip: Vec2, shoulder: Vec2) -> f32 {
    let torso = shoulder - hip;
    if torso.length_squared() < 1e-12 {
        return 0.0;
    }
    // atan2(dx, -dy): 0 when the shoulder is straight above the hip.
    torso.x.atan2(-torso.y).to_degrees()
}

/// Horizontal overstride at contact: ankle X relative to hip X, normalized
/// by estimated leg length (hip-to-ankle vertical distance). Assumes the
/// runner faces +X; see [`compute_overstride`] for facing-aware samples.
pub fn overstride_ratio(hip: Vec2, ankle: Vec2) -> OverstrideSample {
    let delta_x = ankle.x - hip.x;
    let height = (ankle.y - hip.y).abs().max(1.0);
    OverstrideSample {
        ankle_hip_delta_x: delta_x,
        ahead_px: delta_x,
        ahead_cm: None,
        overstride_ratio: delta_x / height,
        knee_flexion_deg: None,
    }
}

#[derive(Default)]
struct FrontalMetrics {
    hip_drop_deg: Option<f32>,
    shoulder_drop_deg: Option<f32>,
    trunk_lateral_lean_deg: Option<f32>,
    left_knee_valgus_deg: Option<f32>,
    right_knee_valgus_deg: Option<f32>,
    left_crossover_px: Option<f32>,
    right_crossover_px: Option<f32>,
}

fn compute_frontal_metrics(pose: &PoseFrame, conf: f32) -> FrontalMetrics {
    let mut out = FrontalMetrics::default();

    if let (Some(lh), Some(rh)) = (
        pose.hip(Side::Left).filter(|k| k.is_visible(conf)),
        pose.hip(Side::Right).filter(|k| k.is_visible(conf)),
    ) {
        let dx = (rh.x - lh.x).abs().max(1.0);
        // Positive = right hip lower (larger Y).
        out.hip_drop_deg = Some(((rh.y - lh.y) / dx).atan().to_degrees());
    }

    if let (Some(ls), Some(rs)) = (
        pose.shoulder(Side::Left).filter(|k| k.is_visible(conf)),
        pose.shoulder(Side::Right).filter(|k| k.is_visible(conf)),
    ) {
        let dx = (rs.x - ls.x).abs().max(1.0);
        out.shoulder_drop_deg = Some(((rs.y - ls.y) / dx).atan().to_degrees());
    }

    if let (Some(hip), Some(shoulder)) = (pose.mid_hip(), pose.mid_shoulder()) {
        out.trunk_lateral_lean_deg = Some(torso_lean_degrees(hip, shoulder));
    }

    let Some(mid_x) = pose.mid_hip().map(|v| v.x) else {
        return out;
    };
    out.left_knee_valgus_deg = knee_valgus_deg(pose, Side::Left, conf, mid_x);
    out.right_knee_valgus_deg = knee_valgus_deg(pose, Side::Right, conf, mid_x);

    let crossover = |side: Side| {
        let hip = pose.hip(side).filter(|k| k.is_visible(conf))?;
        let ankle = pose.ankle(side).filter(|k| k.is_visible(conf))?;
        crossover_px(ankle.x, mid_x, hip.x)
    };
    out.left_crossover_px = crossover(Side::Left);
    out.right_crossover_px = crossover(Side::Right);

    out
}

/// Image-space direction (±1) from a hip toward the pelvic midline, or `None`
/// when the hips overlap (e.g. a side-on runner) and medial is undefined.
///
/// Derived from the data rather than the view so front view (runner's left on
/// image right), back view, and mirrored webcams all get the right sign.
fn medial_dir(hip_x: f32, mid_x: f32) -> Option<f32> {
    let d = mid_x - hip_x;
    (d.abs() >= 1.0).then(|| d.signum())
}

/// Positive = knee collapsed toward the anatomical midline (valgus).
pub fn knee_valgus_deg(pose: &PoseFrame, side: Side, conf: f32, mid_x: f32) -> Option<f32> {
    let hip = pose.hip(side).filter(|k| k.is_visible(conf))?;
    let knee = pose.knee(side).filter(|k| k.is_visible(conf))?;
    let ankle = pose.ankle(side).filter(|k| k.is_visible(conf))?;
    let medial = medial_dir(hip.x, mid_x)?;

    let h = hip.as_vec2();
    let k = knee.as_vec2();
    let a = ankle.as_vec2();
    let line = a - h;
    let len2 = line.length_squared().max(1e-6);
    let t = ((k - h).dot(line) / len2).clamp(0.0, 1.0);
    let proj = h + line * t;
    let offset_medial = (k.x - proj.x) * medial;
    Some((offset_medial / line.length().max(1.0)).atan().to_degrees())
}

/// Positive when the ankle has crossed past the pelvic midline; negative when
/// it stays on its own side (normal step width).
pub fn crossover_px(ankle_x: f32, mid_x: f32, hip_x: f32) -> Option<f32> {
    Some((ankle_x - mid_x) * medial_dir(hip_x, mid_x)?)
}

fn compute_overstride(
    contact: &LegSnapshot,
    calibration: Option<&crate::calibration::Calibration>,
) -> Option<OverstrideSample> {
    let (hip, ankle) = (contact.hip?, contact.ankle);
    let mut sample = overstride_ratio(hip, ankle);
    sample.knee_flexion_deg = contact.knee_flexion_deg();
    if let Some(cal) = calibration {
        sample.ahead_px = cal.overstride_signed_px(sample.ankle_hip_delta_x);
        sample.ahead_cm = cal.px_to_cm(sample.ahead_px);
        let leg = (ankle.y - hip.y).abs().max(1.0);
        sample.overstride_ratio = sample.ahead_px / leg;
    }
    Some(sample)
}

/// Cadence in steps per minute from strike timestamps in a rolling window.
///
/// Uses the median same-foot stride interval, so an occluded far leg (common
/// in side view) or an occasional missed strike does not skew the estimate.
/// Falls back to merged left/right step timing until a full stride is seen.
pub fn cadence_from_strikes(left: &[f64], right: &[f64], window_secs: f64) -> Option<f32> {
    if window_secs <= 0.0 {
        return None;
    }
    let mut strides: Vec<f64> = left
        .windows(2)
        .chain(right.windows(2))
        .map(|w| w[1] - w[0])
        .filter(|d| (0.3..=3.0).contains(d))
        .collect();
    if let Some(stride) = median(&mut strides) {
        return Some((120.0 / stride) as f32);
    }
    let mut times: Vec<f64> = left.iter().chain(right).copied().collect();
    times.sort_by(f64::total_cmp);
    let mut steps: Vec<f64> = times
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|d| (0.15..=1.5).contains(d))
        .collect();
    median(&mut steps).map(|step| (60.0 / step) as f32)
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) * 0.5
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::CameraView;
    use approx::assert_relative_eq;

    #[test]
    fn right_angle_at_vertex() {
        let a = Vec2::new(0.0, 0.0);
        let v = Vec2::new(0.0, 1.0);
        let c = Vec2::new(1.0, 1.0);
        assert_relative_eq!(angle_degrees(a, v, c), 90.0, epsilon = 1e-3);
    }

    #[test]
    fn straight_leg_is_180() {
        let hip = Vec2::new(0.0, 0.0);
        let knee = Vec2::new(0.0, 1.0);
        let ankle = Vec2::new(0.0, 2.0);
        assert_relative_eq!(angle_degrees(hip, knee, ankle), 180.0, epsilon = 1e-3);
    }

    #[test]
    fn acute_knee_flexion() {
        let hip = Vec2::new(0.0, 0.0);
        let knee = Vec2::new(0.0, 1.0);
        let ankle = Vec2::new(0.5, 1.0);
        let deg = angle_degrees(hip, knee, ankle);
        assert_relative_eq!(deg, 90.0, epsilon = 1e-3);
    }

    #[test]
    fn degenerate_points_return_zero() {
        let p = Vec2::new(1.0, 1.0);
        assert_eq!(angle_degrees(p, p, Vec2::new(2.0, 2.0)), 0.0);
    }

    #[test]
    fn torso_lean_upright_is_near_zero() {
        let hip = Vec2::new(100.0, 200.0);
        let shoulder = Vec2::new(100.0, 100.0); // directly above in image space
        assert_relative_eq!(torso_lean_degrees(hip, shoulder), 0.0, epsilon = 1e-3);
    }

    #[test]
    fn torso_lean_forward_positive() {
        let hip = Vec2::new(100.0, 200.0);
        let shoulder = Vec2::new(120.0, 100.0);
        let lean = torso_lean_degrees(hip, shoulder);
        assert!(lean > 5.0, "expected forward lean, got {lean}");
    }

    #[test]
    fn overstride_ratio_scales_with_height() {
        let hip = Vec2::new(100.0, 100.0);
        let ankle = Vec2::new(130.0, 200.0); // delta_x=30, height=100
        let sample = overstride_ratio(hip, ankle);
        assert_relative_eq!(sample.ankle_hip_delta_x, 30.0, epsilon = 1e-3);
        assert_relative_eq!(sample.overstride_ratio, 0.3, epsilon = 1e-3);
    }

    #[test]
    fn cadence_from_even_strikes() {
        // 10 steps over 5 seconds → 108 SPM using (n-1)/span * 60
        let left: Vec<f64> = (0..5).map(|i| i as f64).collect();
        let right: Vec<f64> = (0..5).map(|i| i as f64 + 0.5).collect();
        let spm = cadence_from_strikes(&left, &right, 5.0).unwrap();
        // span = 4.5, total strikes = 10, (10-1)/4.5 * 60 = 120
        assert_relative_eq!(spm, 120.0, epsilon = 1.0);
    }

    #[test]
    fn cadence_needs_two_strikes() {
        assert!(cadence_from_strikes(&[1.0], &[], 5.0).is_none());
    }

    #[test]
    fn foot_strike_on_velocity_reversal() {
        let mut tracker = GaitTracker::new(5.0);
        // Simulate ankle descending then ascending (image Y).
        let mut landmarks = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
        landmarks[Landmark::LeftAnkle as usize] = Keypoint::new(50.0, 100.0, 1.0);
        landmarks[Landmark::LeftHip as usize] = Keypoint::new(50.0, 50.0, 1.0);
        landmarks[Landmark::LeftKnee as usize] = Keypoint::new(50.0, 75.0, 1.0);
        landmarks[Landmark::RightAnkle as usize] = Keypoint::new(60.0, 100.0, 1.0);
        landmarks[Landmark::RightHip as usize] = Keypoint::new(60.0, 50.0, 1.0);
        landmarks[Landmark::RightKnee as usize] = Keypoint::new(60.0, 75.0, 1.0);
        landmarks[Landmark::LeftShoulder as usize] = Keypoint::new(50.0, 20.0, 1.0);
        landmarks[Landmark::RightShoulder as usize] = Keypoint::new(60.0, 20.0, 1.0);

        let ys = [100.0, 120.0, 140.0, 160.0, 150.0, 130.0];
        let mut saw_strike = false;
        for (i, &y) in ys.iter().enumerate() {
            landmarks[Landmark::LeftAnkle as usize].y = y;
            let pose = PoseFrame {
                frame_index: i as u64,
                timestamp_secs: i as f64 * 0.016,
                landmarks: landmarks.clone(),
                roi: None,
                pose_presence: 1.0,
                person_detected: true,
            };
            let m = tracker.update(&pose, None, CameraView::Side);
            if m.left_foot_strike {
                saw_strike = true;
            }
        }
        assert!(
            saw_strike,
            "expected foot strike when ankle reverse at bottom"
        );
    }

    /// Ankle Y for a planted-foot running cycle: flat stance, then a swing arc
    /// that lands while still descending (no "bounce" at contact).
    fn running_ankle_y(phase: f64, ground: f32, lift: f32) -> f32 {
        const STANCE: f64 = 0.35;
        let u = phase.rem_euclid(1.0);
        if u < STANCE {
            ground
        } else {
            let s = (u - STANCE) / (1.0 - STANCE);
            ground - lift * (std::f64::consts::PI * s).sin() as f32
        }
    }

    /// Run a synthetic side-view treadmill clip through the tracker.
    /// Returns (strike times, final metrics).
    fn simulate_run(
        spm: f64,
        fps: f64,
        secs: f64,
        scale: f32,
        right_visible: bool,
    ) -> (Vec<f64>, GaitMetrics) {
        let stride_secs = 120.0 / spm;
        let mut tracker = GaitTracker::new(5.0);
        let mut strikes = Vec::new();
        let mut last = None;
        let frames = (secs * fps) as u64;
        for i in 0..frames {
            let t = i as f64 / fps;
            // Deterministic ±1.5 px jitter.
            let jitter = |k: u64| (((i * 7919 + k * 104_729) % 31) as f32 / 10.0 - 1.5) * scale;
            let mut lm = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
            let hip_y = 300.0 * scale;
            let ground = 700.0 * scale;
            let lift = 100.0 * scale;
            for (side, offset, visible) in
                [(Side::Left, 0.0, true), (Side::Right, 0.5, right_visible)]
            {
                let conf = if visible { 0.95 } else { 0.1 };
                let ay = running_ankle_y(t / stride_secs + offset, ground, lift)
                    + jitter(offset as u64 + 1);
                let (h, k, a) = match side {
                    Side::Left => (Landmark::LeftHip, Landmark::LeftKnee, Landmark::LeftAnkle),
                    Side::Right => (
                        Landmark::RightHip,
                        Landmark::RightKnee,
                        Landmark::RightAnkle,
                    ),
                };
                lm[h as usize] = Keypoint::new(400.0 * scale, hip_y, 0.95);
                lm[k as usize] = Keypoint::new(420.0 * scale, (hip_y + ay) * 0.5, conf);
                lm[a as usize] = Keypoint::new(400.0 * scale, ay, conf);
            }
            lm[Landmark::LeftShoulder as usize] = Keypoint::new(410.0 * scale, 80.0 * scale, 0.95);
            lm[Landmark::RightShoulder as usize] = Keypoint::new(410.0 * scale, 80.0 * scale, 0.95);
            let pose = PoseFrame {
                frame_index: i,
                timestamp_secs: t,
                landmarks: lm,
                roi: None,
                pose_presence: 1.0,
                person_detected: true,
            };
            let m = tracker.update(&pose, None, CameraView::Side);
            if m.left_foot_strike || m.right_foot_strike {
                strikes.push(t);
            }
            last = Some(m);
        }
        (strikes, last.unwrap())
    }

    #[test]
    fn planted_foot_contacts_drive_cadence() {
        for spm in [160.0, 175.0, 190.0] {
            let (strikes, m) = simulate_run(spm, 60.0, 10.0, 1.0, true);
            // ~spm/6 steps in 10 s, minus warm-up.
            let expected = spm / 6.0;
            assert!(
                strikes.len() as f64 >= expected - 3.0 && strikes.len() as f64 <= expected + 1.0,
                "spm={spm}: {} strikes, expected ≈{expected}",
                strikes.len()
            );
            let cadence = m.cadence_spm.expect("cadence");
            assert!(
                (cadence as f64 - spm).abs() < 4.0,
                "spm={spm}: got {cadence}"
            );
        }
    }

    #[test]
    fn strike_fires_near_initial_contact() {
        let spm = 180.0;
        let stride = 120.0 / spm;
        let (strikes, _) = simulate_run(spm, 60.0, 6.0, 1.0, false);
        assert!(strikes.len() >= 6, "got {strikes:?}");
        for &t in &strikes {
            // Left foot lands at integer stride phases.
            let phase = (t / stride).rem_euclid(1.0);
            let err = phase.min(1.0 - phase) * stride;
            assert!(err < 0.06, "strike at t={t:.3} is {err:.3}s from contact");
        }
    }

    #[test]
    fn cadence_survives_occluded_far_leg() {
        let (_, m) = simulate_run(176.0, 60.0, 10.0, 1.0, false);
        let cadence = m.cadence_spm.expect("cadence");
        assert!((cadence - 176.0).abs() < 4.0, "got {cadence}");
    }

    #[test]
    fn strike_detection_is_resolution_independent() {
        for scale in [0.4, 2.5] {
            let (_, m) = simulate_run(172.0, 30.0, 10.0, scale, true);
            let cadence = m.cadence_spm.expect("cadence");
            assert!(
                (cadence - 172.0).abs() < 5.0,
                "scale={scale}: got {cadence}"
            );
        }
    }

    #[test]
    fn contact_stats_hold_between_strikes() {
        let (_, m) = simulate_run(175.0, 60.0, 6.0, 1.0, true);
        assert!(!m.left_foot_strike && !m.right_foot_strike || m.contact_stats.is_some());
        let stats = m
            .contact_stats
            .expect("contact stats after several strides");
        assert!(stats.contacts >= 4);
        let knee = stats.knee_flexion_deg.expect("knee flexion at IC");
        assert!((0.0..90.0).contains(&knee), "knee flexion {knee}");
        assert!(stats.overstride_ratio.is_some());
    }

    #[test]
    fn no_strikes_when_standing_still() {
        let mut tracker = GaitTracker::new(5.0);
        let mut lm = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
        for (h, k, a, x) in [
            (
                Landmark::LeftHip,
                Landmark::LeftKnee,
                Landmark::LeftAnkle,
                390.0,
            ),
            (
                Landmark::RightHip,
                Landmark::RightKnee,
                Landmark::RightAnkle,
                410.0,
            ),
        ] {
            lm[h as usize] = Keypoint::new(x, 300.0, 0.95);
            lm[k as usize] = Keypoint::new(x, 500.0, 0.95);
            lm[a as usize] = Keypoint::new(x, 700.0, 0.95);
        }
        for i in 0..600u64 {
            let mut lm = lm.clone();
            // ±2 px detector jitter on the ankles.
            let j = ((i * 37) % 5) as f32 - 2.0;
            lm[Landmark::LeftAnkle as usize].y += j;
            lm[Landmark::RightAnkle as usize].y -= j;
            let pose = PoseFrame {
                frame_index: i,
                timestamp_secs: i as f64 / 60.0,
                landmarks: lm,
                roi: None,
                pose_presence: 1.0,
                person_detected: true,
            };
            let m = tracker.update(&pose, None, CameraView::Side);
            assert!(
                !m.left_foot_strike && !m.right_foot_strike,
                "jitter strike at frame {i}"
            );
        }
    }

    #[test]
    fn valgus_sign_is_view_independent() {
        // Front view: runner's left appears on image right. Knees collapse inward.
        let mut lm = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
        lm[Landmark::LeftHip as usize] = Keypoint::new(120.0, 100.0, 1.0);
        lm[Landmark::RightHip as usize] = Keypoint::new(80.0, 100.0, 1.0);
        lm[Landmark::LeftKnee as usize] = Keypoint::new(112.0, 150.0, 1.0);
        lm[Landmark::RightKnee as usize] = Keypoint::new(88.0, 150.0, 1.0);
        lm[Landmark::LeftAnkle as usize] = Keypoint::new(120.0, 200.0, 1.0);
        lm[Landmark::RightAnkle as usize] = Keypoint::new(80.0, 200.0, 1.0);
        let front = PoseFrame {
            frame_index: 0,
            timestamp_secs: 0.0,
            landmarks: lm.clone(),
            roi: None,
            pose_presence: 1.0,
            person_detected: true,
        };
        // Back view: mirror image horizontally — same anatomy.
        let mut back = front.clone();
        for kp in &mut back.landmarks {
            if kp.confidence > 0.0 {
                kp.x = 200.0 - kp.x;
            }
        }
        for pose in [&front, &back] {
            let l = knee_valgus_deg(pose, Side::Left, 0.3, pose.mid_hip().unwrap().x).unwrap();
            let r = knee_valgus_deg(pose, Side::Right, 0.3, pose.mid_hip().unwrap().x).unwrap();
            assert!(l > 3.0 && r > 3.0, "valgus should be positive: L {l} R {r}");
        }
    }

    #[test]
    fn crossover_positive_when_past_midline() {
        // Hip at 90 → midline is +X; ankle at 110 has crossed.
        assert!(crossover_px(110.0, 100.0, 90.0).unwrap() > 0.0);
        // Mirrored: hip at 110 → midline is −X.
        assert!(crossover_px(90.0, 100.0, 110.0).unwrap() > 0.0);
        // Ankle on its own side of the midline.
        assert!(crossover_px(85.0, 100.0, 90.0).unwrap() < 0.0);
        // Overlapping hips (side-on runner): undefined.
        assert!(crossover_px(85.0, 100.0, 100.0).is_none());
    }

    #[test]
    fn torso_lean_signs_with_x() {
        let hip = Vec2::new(100.0, 200.0);
        assert!(torso_lean_degrees(hip, Vec2::new(120.0, 100.0)) > 0.0);
        assert!(torso_lean_degrees(hip, Vec2::new(80.0, 100.0)) < 0.0);
        assert_relative_eq!(
            torso_lean_degrees(hip, Vec2::new(200.0, 100.0)),
            45.0,
            epsilon = 1e-3
        );
    }

    #[test]
    fn frontal_view_fills_hip_drop() {
        let mut landmarks = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
        landmarks[Landmark::LeftHip as usize] = Keypoint::new(80.0, 100.0, 1.0);
        landmarks[Landmark::RightHip as usize] = Keypoint::new(120.0, 110.0, 1.0);
        landmarks[Landmark::LeftShoulder as usize] = Keypoint::new(85.0, 40.0, 1.0);
        landmarks[Landmark::RightShoulder as usize] = Keypoint::new(115.0, 40.0, 1.0);
        landmarks[Landmark::LeftKnee as usize] = Keypoint::new(80.0, 150.0, 1.0);
        landmarks[Landmark::RightKnee as usize] = Keypoint::new(120.0, 150.0, 1.0);
        landmarks[Landmark::LeftAnkle as usize] = Keypoint::new(80.0, 200.0, 1.0);
        landmarks[Landmark::RightAnkle as usize] = Keypoint::new(120.0, 200.0, 1.0);
        let pose = PoseFrame {
            frame_index: 0,
            timestamp_secs: 0.0,
            landmarks,
            roi: None,
            pose_presence: 1.0,
            person_detected: true,
        };
        let mut tracker = GaitTracker::new(5.0);
        let m = tracker.update(&pose, None, CameraView::Front);
        assert!(m.hip_drop_deg.is_some());
        assert!(m.hip_drop_deg.unwrap() > 0.0); // right hip lower
        assert!(m.torso_lean_deg.is_none()); // sagittal lean unused in front view
        assert_eq!(m.view, CameraView::Front);
        assert!(m.person_detected);
    }

    #[test]
    fn person_quality_requires_torso_and_leg() {
        let mut landmarks = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
        assert!(!assess_person_quality(&landmarks, 1.0));
        landmarks[Landmark::LeftHip as usize] = Keypoint::new(80.0, 100.0, 1.0);
        landmarks[Landmark::RightHip as usize] = Keypoint::new(120.0, 100.0, 1.0);
        landmarks[Landmark::LeftShoulder as usize] = Keypoint::new(85.0, 40.0, 1.0);
        landmarks[Landmark::RightShoulder as usize] = Keypoint::new(115.0, 40.0, 1.0);
        landmarks[Landmark::LeftKnee as usize] = Keypoint::new(80.0, 150.0, 1.0);
        landmarks[Landmark::LeftAnkle as usize] = Keypoint::new(80.0, 200.0, 1.0);
        assert!(assess_person_quality(&landmarks, 0.9));
        assert!(!assess_person_quality(&landmarks, 0.2));
    }

    #[test]
    fn skipped_when_person_not_detected() {
        let landmarks = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
        let pose = PoseFrame {
            frame_index: 0,
            timestamp_secs: 1.0,
            landmarks,
            roi: None,
            pose_presence: 0.1,
            person_detected: false,
        };
        let mut tracker = GaitTracker::new(5.0);
        let m = tracker.update(&pose, None, CameraView::Side);
        assert!(!m.person_detected);
        assert!(m.torso_lean_deg.is_none());
        assert!(!m.left_foot_strike);
    }
}
