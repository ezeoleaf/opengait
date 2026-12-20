//! Side-view calibration: runner facing direction and pixel → centimetre scale.

use crate::biomechanics::{Keypoint, Landmark, PoseFrame};
use serde::{Deserialize, Serialize};

/// Which way the runner faces in the image (side-view camera).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Facing {
    /// Runner faces image −X (typical treadmill cam on the right side of the belt).
    Left,
    /// Runner faces image +X.
    Right,
    /// Infer from nose / shoulder horizontal offset each frame.
    #[default]
    Auto,
}

impl Facing {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "left" | "l" => Some(Self::Left),
            "right" | "r" => Some(Self::Right),
            "auto" | "a" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// Hip-joint → ankle length (thigh + shank) as a fraction of stature
/// (Winter, *Biomechanics and Motor Control of Human Movement*: 0.245 + 0.246).
const LEG_FRACTION_OF_HEIGHT: f32 = 0.491;
/// Auto-facing switches only once the vote EMA passes this magnitude.
const FACING_HYSTERESIS: f32 = 0.35;

/// Persistent calibration knobs for a session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    pub facing: Facing,
    /// Optional known runner stature in centimetres (used to derive cm/px).
    pub height_cm: Option<f32>,
    /// Smoothed centimetres per pixel (None until height + pose available).
    pub cm_per_px: Option<f32>,
    /// Last resolved facing (Auto → Left/Right).
    pub resolved_facing: Facing,
    /// Near-maximum hip→knee→ankle length in pixels (least foreshortened).
    #[serde(skip)]
    leg_px: Option<f32>,
    /// EMA of per-frame facing votes in \[-1, 1\] (+1 = facing right).
    #[serde(skip)]
    facing_score: f32,
}

impl Calibration {
    pub fn new(facing: Facing, height_cm: Option<f32>) -> Self {
        Self {
            facing,
            height_cm,
            cm_per_px: None,
            resolved_facing: match facing {
                Facing::Auto => Facing::Right,
                other => other,
            },
            leg_px: None,
            facing_score: 0.0,
        }
    }

    /// Update facing (if Auto) and cm/px from the current pose.
    pub fn update(&mut self, pose: &PoseFrame) {
        if self.facing == Facing::Auto {
            if let Some(vote) = facing_vote(pose) {
                self.facing_score += 0.15 * (vote - self.facing_score);
                if self.facing_score > FACING_HYSTERESIS {
                    self.resolved_facing = Facing::Right;
                } else if self.facing_score < -FACING_HYSTERESIS {
                    self.resolved_facing = Facing::Left;
                }
            }
        } else {
            self.resolved_facing = self.facing;
        }

        if let Some(sample) = leg_length_px(pose).filter(|&px| px > 40.0) {
            // Rise quickly, decay slowly: track the unforeshortened leg length
            // (a bent or out-of-plane leg only ever looks shorter).
            self.leg_px = Some(match self.leg_px {
                Some(prev) if sample > prev => prev + 0.2 * (sample - prev),
                Some(prev) => prev + 0.02 * (sample - prev),
                None => sample,
            });
        }
        if let (Some(height_cm), Some(leg_px)) = (self.height_cm, self.leg_px) {
            self.cm_per_px = Some(height_cm * LEG_FRACTION_OF_HEIGHT / leg_px);
        }
    }

    /// Convert image-space Δx (ankle ahead of hip in +X) into “ahead of COM”
    /// along the running direction, in centimetres when calibrated.
    pub fn overstride_signed_px(&self, ankle_hip_delta_x: f32) -> f32 {
        match self.resolved_facing {
            Facing::Right | Facing::Auto => ankle_hip_delta_x,
            Facing::Left => -ankle_hip_delta_x,
        }
    }

    pub fn px_to_cm(&self, px: f32) -> Option<f32> {
        self.cm_per_px.map(|s| px * s)
    }

    /// Torso lean positive when leaning into the running direction.
    pub fn signed_torso_lean(&self, raw_lean_deg: f32) -> f32 {
        match self.resolved_facing {
            Facing::Right | Facing::Auto => raw_lean_deg,
            Facing::Left => -raw_lean_deg,
        }
    }
}

fn kp(pose: &PoseFrame, id: Landmark) -> Option<&Keypoint> {
    pose.get(id).filter(|k| k.is_visible(0.4))
}

/// +1 when this frame suggests the runner faces +X, −1 for −X.
///
/// Toes point in the running direction (most reliable when visible); the nose
/// sits ahead of the hips. Votes are averaged.
fn facing_vote(pose: &PoseFrame) -> Option<f32> {
    let mut votes = Vec::with_capacity(3);
    for (heel, toe) in [
        (Landmark::LeftHeel, Landmark::LeftFootIndex),
        (Landmark::RightHeel, Landmark::RightFootIndex),
    ] {
        if let (Some(h), Some(t)) = (kp(pose, heel), kp(pose, toe)) {
            if (t.x - h.x).abs() > 2.0 {
                votes.push((t.x - h.x).signum());
            }
        }
    }
    if let (Some(nose), Some(mid_hip)) = (kp(pose, Landmark::Nose), pose.mid_hip()) {
        if (nose.x - mid_hip.x).abs() > 2.0 {
            votes.push((nose.x - mid_hip.x).signum());
        }
    }
    (!votes.is_empty()).then(|| votes.iter().sum::<f32>() / votes.len() as f32)
}

/// Longest visible hip → knee → ankle chain in pixels.
fn leg_length_px(pose: &PoseFrame) -> Option<f32> {
    [
        (Landmark::LeftHip, Landmark::LeftKnee, Landmark::LeftAnkle),
        (
            Landmark::RightHip,
            Landmark::RightKnee,
            Landmark::RightAnkle,
        ),
    ]
    .into_iter()
    .filter_map(|(h, k, a)| {
        let (h, k, a) = (
            kp(pose, h)?.as_vec2(),
            kp(pose, k)?.as_vec2(),
            kp(pose, a)?.as_vec2(),
        );
        Some(h.distance(k) + k.distance(a))
    })
    .reduce(f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(nose_x: f32, toe_dx: f32, thigh: f32) -> PoseFrame {
        let mut lm = vec![Keypoint::new(0.0, 0.0, 0.0); 33];
        let mut set = |id: Landmark, x: f32, y: f32| lm[id as usize] = Keypoint::new(x, y, 0.9);
        set(Landmark::Nose, nose_x, 50.0);
        set(Landmark::LeftHip, 100.0, 300.0);
        set(Landmark::RightHip, 100.0, 300.0);
        set(Landmark::LeftKnee, 100.0, 300.0 + thigh);
        set(Landmark::LeftAnkle, 100.0, 300.0 + 2.0 * thigh);
        set(Landmark::LeftHeel, 95.0, 310.0 + 2.0 * thigh);
        set(Landmark::LeftFootIndex, 95.0 + toe_dx, 312.0 + 2.0 * thigh);
        PoseFrame {
            frame_index: 0,
            timestamp_secs: 0.0,
            landmarks: lm,
            roi: None,
            pose_presence: 1.0,
            person_detected: true,
        }
    }

    #[test]
    fn cm_per_px_from_leg_segments() {
        let mut cal = Calibration::new(Facing::Right, Some(180.0));
        // Leg = 2 × 200 px ↔ 0.491 × 180 cm.
        for _ in 0..50 {
            cal.update(&pose(120.0, 20.0, 200.0));
        }
        let expected = 180.0 * LEG_FRACTION_OF_HEIGHT / 400.0;
        assert!((cal.cm_per_px.unwrap() - expected).abs() < 1e-3);
        // A briefly bent / foreshortened leg barely moves the scale.
        cal.update(&pose(120.0, 20.0, 150.0));
        assert!((cal.cm_per_px.unwrap() - expected).abs() / expected < 0.02);
    }

    #[test]
    fn auto_facing_resists_single_frame_flips() {
        let mut cal = Calibration::new(Facing::Auto, None);
        for _ in 0..30 {
            cal.update(&pose(80.0, -20.0, 200.0));
        }
        assert_eq!(cal.resolved_facing, Facing::Left);
        // One contradictory frame does not flip it.
        cal.update(&pose(120.0, 20.0, 200.0));
        assert_eq!(cal.resolved_facing, Facing::Left);
        for _ in 0..30 {
            cal.update(&pose(120.0, 20.0, 200.0));
        }
        assert_eq!(cal.resolved_facing, Facing::Right);
    }
}
