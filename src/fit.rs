//! Garmin / ANT+ `.fit` activity import for cadence (and friends) comparison.
//!
//! Align FIT samples to the camera / video timeline with an optional offset,
//! then report per-frame deltas (camera cadence − FIT cadence).

use anyhow::{bail, Context, Result};
use fitparser::profile::MesgNum;
use fitparser::Value;
use serde::Serialize;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// One timestamped FIT sample used for comparison.
#[derive(Debug, Clone, Serialize)]
pub struct FitSample {
    /// Seconds from the first record in the file (after offset applied at lookup).
    pub t_secs: f64,
    pub cadence_spm: Option<f32>,
    pub heart_rate_bpm: Option<f32>,
    /// Speed in metres per second when present.
    pub speed_mps: Option<f32>,
}

/// Loaded FIT activity ready for time-aligned lookup.
#[derive(Debug, Clone, Serialize)]
pub struct FitSeries {
    pub path: String,
    pub samples: Vec<FitSample>,
    /// Seconds added to camera/video time when sampling FIT (`t_fit = t_cam + offset`).
    pub offset_secs: f64,
}

/// Per-frame comparison payload embedded in the metrics WebSocket envelope.
#[derive(Debug, Clone, Serialize)]
pub struct FitCompare {
    pub cadence_spm: Option<f32>,
    pub heart_rate_bpm: Option<f32>,
    pub speed_mps: Option<f32>,
    /// Camera cadence − FIT cadence (positive = camera higher).
    pub cadence_delta_spm: Option<f32>,
}

/// End-of-session summary (video finished or process exit).
#[derive(Debug, Clone, Serialize)]
pub struct FitCompareSummary {
    pub fit_path: String,
    pub samples: usize,
    pub duration_secs: f64,
    pub mean_fit_cadence_spm: Option<f32>,
    pub mean_camera_cadence_spm: Option<f32>,
    pub mean_abs_cadence_delta_spm: Option<f32>,
    pub compared_frames: u64,
}

#[derive(Default)]
struct CompareAccum {
    fit_sum: f64,
    fit_n: u64,
    cam_sum: f64,
    cam_n: u64,
    abs_delta_sum: f64,
    delta_n: u64,
    compared: u64,
}

impl CompareAccum {
    fn push(&mut self, camera_cadence: Option<f32>, fit: &FitCompare) {
        self.compared += 1;
        if let Some(c) = camera_cadence {
            self.cam_sum += c as f64;
            self.cam_n += 1;
        }
        if let Some(c) = fit.cadence_spm {
            self.fit_sum += c as f64;
            self.fit_n += 1;
        }
        if let Some(d) = fit.cadence_delta_spm {
            self.abs_delta_sum += d.abs() as f64;
            self.delta_n += 1;
        }
    }

    fn summary(&self, series: &FitSeries) -> FitCompareSummary {
        FitCompareSummary {
            fit_path: series.path.clone(),
            samples: series.samples.len(),
            duration_secs: series.samples.last().map(|s| s.t_secs).unwrap_or(0.0),
            mean_fit_cadence_spm: if self.fit_n > 0 {
                Some((self.fit_sum / self.fit_n as f64) as f32)
            } else {
                None
            },
            mean_camera_cadence_spm: if self.cam_n > 0 {
                Some((self.cam_sum / self.cam_n as f64) as f32)
            } else {
                None
            },
            mean_abs_cadence_delta_spm: if self.delta_n > 0 {
                Some((self.abs_delta_sum / self.delta_n as f64) as f32)
            } else {
                None
            },
            compared_frames: self.compared,
        }
    }
}

/// Mutable helper that accumulates comparison stats across a session.
#[derive(Default)]
pub struct FitComparator {
    series: Option<FitSeries>,
    accum: CompareAccum,
}

impl FitComparator {
    pub fn new(series: Option<FitSeries>) -> Self {
        Self {
            series,
            accum: CompareAccum::default(),
        }
    }

    pub fn is_active(&self) -> bool {
        self.series.is_some()
    }

    pub fn compare(&mut self, t_secs: f64, camera_cadence: Option<f32>) -> Option<FitCompare> {
        let series = self.series.as_ref()?;
        let sample = series.sample_at(t_secs)?;
        let cadence_delta_spm = match (camera_cadence, sample.cadence_spm) {
            (Some(cam), Some(fit)) => Some(cam - fit),
            _ => None,
        };
        let cmp = FitCompare {
            cadence_spm: sample.cadence_spm,
            heart_rate_bpm: sample.heart_rate_bpm,
            speed_mps: sample.speed_mps,
            cadence_delta_spm,
        };
        self.accum.push(camera_cadence, &cmp);
        Some(cmp)
    }

    pub fn summary(&self) -> Option<FitCompareSummary> {
        self.series.as_ref().map(|s| self.accum.summary(s))
    }
}

impl FitSeries {
    pub fn load(path: impl AsRef<Path>, offset_secs: f64) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("open FIT file {}", path_ref.display()))?;
        let mut reader = BufReader::new(file);
        let records = fitparser::from_reader(&mut reader)
            .with_context(|| format!("parse FIT file {}", path_ref.display()))?;

        let mut samples = Vec::new();
        let mut t0: Option<f64> = None;

        for rec in records {
            if rec.kind() != MesgNum::Record {
                continue;
            }
            let mut cadence = None;
            let mut hr = None;
            let mut speed = None;
            let mut t_abs: Option<f64> = None;

            for field in rec.fields() {
                match field.name() {
                    "timestamp" => {
                        if let Value::Timestamp(ts) = field.value() {
                            t_abs = Some(ts.timestamp() as f64);
                        }
                    }
                    "cadence" | "fractional_cadence" => {
                        // Running cadence in FIT is often steps/min already on modern devices;
                        // some bike files store rev/min — we treat the field as SPM for run files.
                        if field.name() == "fractional_cadence" {
                            continue;
                        }
                        cadence = value_as_f32(field.value()).or(cadence);
                    }
                    "heart_rate" => hr = value_as_f32(field.value()).or(hr),
                    "enhanced_speed" | "speed" => {
                        if speed.is_none() {
                            speed = value_as_f32(field.value());
                        }
                    }
                    _ => {}
                }
            }

            // Skip empty records.
            if cadence.is_none() && hr.is_none() && speed.is_none() {
                continue;
            }

            let t_secs = if let Some(abs) = t_abs {
                let base = *t0.get_or_insert(abs);
                abs - base
            } else {
                samples.last().map(|s: &FitSample| s.t_secs + 1.0).unwrap_or(0.0)
            };

            samples.push(FitSample {
                t_secs,
                cadence_spm: cadence,
                heart_rate_bpm: hr,
                speed_mps: speed,
            });
        }

        if samples.is_empty() {
            bail!(
                "no usable record samples (cadence/HR/speed) in {}",
                path_ref.display()
            );
        }

        tracing::info!(
            "loaded FIT {} ({} samples, {:.1}s, offset={offset_secs:.1}s)",
            path_ref.display(),
            samples.len(),
            samples.last().map(|s| s.t_secs).unwrap_or(0.0),
        );

        Ok(Self {
            path: path_ref.display().to_string(),
            samples,
            offset_secs,
        })
    }

    /// Nearest-neighbour sample at camera/video time `t_secs`.
    pub fn sample_at(&self, t_secs: f64) -> Option<&FitSample> {
        if self.samples.is_empty() {
            return None;
        }
        let t = t_secs + self.offset_secs;
        // Binary search by t_secs.
        let idx = match self
            .samples
            .binary_search_by(|s| s.t_secs.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal))
        {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) if i >= self.samples.len() => self.samples.len() - 1,
            Err(i) => {
                let before = &self.samples[i - 1];
                let after = &self.samples[i];
                if (t - before.t_secs).abs() <= (after.t_secs - t).abs() {
                    i - 1
                } else {
                    i
                }
            }
        };
        Some(&self.samples[idx])
    }
}

fn value_as_f32(v: &Value) -> Option<f32> {
    match v {
        Value::Byte(x) => Some(*x as f32),
        Value::Enum(x) => Some(*x as f32),
        Value::SInt8(x) => Some(*x as f32),
        Value::UInt8(x) => Some(*x as f32),
        Value::UInt8z(x) => Some(*x as f32),
        Value::SInt16(x) => Some(*x as f32),
        Value::UInt16(x) => Some(*x as f32),
        Value::UInt16z(x) => Some(*x as f32),
        Value::SInt32(x) => Some(*x as f32),
        Value::UInt32(x) => Some(*x as f32),
        Value::UInt32z(x) => Some(*x as f32),
        Value::SInt64(x) => Some(*x as f32),
        Value::UInt64(x) => Some(*x as f32),
        Value::UInt64z(x) => Some(*x as f32),
        Value::Float32(x) => Some(*x),
        Value::Float64(x) => Some(*x as f32),
        Value::String(s) => s.parse().ok(),
        Value::Timestamp(_) | Value::Array(_) | Value::Invalid => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_at_picks_nearest() {
        let series = FitSeries {
            path: "test".into(),
            offset_secs: 0.0,
            samples: vec![
                FitSample {
                    t_secs: 0.0,
                    cadence_spm: Some(160.0),
                    heart_rate_bpm: None,
                    speed_mps: None,
                },
                FitSample {
                    t_secs: 10.0,
                    cadence_spm: Some(180.0),
                    heart_rate_bpm: None,
                    speed_mps: None,
                },
            ],
        };
        assert_eq!(series.sample_at(1.0).unwrap().cadence_spm, Some(160.0));
        assert_eq!(series.sample_at(9.0).unwrap().cadence_spm, Some(180.0));
        assert_eq!(series.sample_at(100.0).unwrap().cadence_spm, Some(180.0));
    }

    #[test]
    fn offset_shifts_lookup() {
        let series = FitSeries {
            path: "test".into(),
            offset_secs: 5.0,
            samples: vec![FitSample {
                t_secs: 5.0,
                cadence_spm: Some(170.0),
                heart_rate_bpm: None,
                speed_mps: None,
            }],
        };
        // camera t=0 → fit t=5
        assert_eq!(series.sample_at(0.0).unwrap().cadence_spm, Some(170.0));
    }

    #[test]
    fn comparator_tracks_delta() {
        let series = FitSeries {
            path: "test".into(),
            offset_secs: 0.0,
            samples: vec![FitSample {
                t_secs: 0.0,
                cadence_spm: Some(170.0),
                heart_rate_bpm: Some(140.0),
                speed_mps: None,
            }],
        };
        let mut cmp = FitComparator::new(Some(series));
        let row = cmp.compare(0.0, Some(178.0)).unwrap();
        assert_eq!(row.cadence_delta_spm, Some(8.0));
        let summary = cmp.summary().unwrap();
        assert_eq!(summary.compared_frames, 1);
        assert!((summary.mean_abs_cadence_delta_spm.unwrap() - 8.0).abs() < 1e-3);
    }

    #[test]
    fn loads_fixture_activity_fit() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/Activity.fit");
        // Fixture may be a short activity without cadence — just ensure parse doesn't panic hard.
        match FitSeries::load(path, 0.0) {
            Ok(s) => assert!(!s.samples.is_empty()),
            Err(e) => {
                // Accept "no usable samples" for the tiny SDK fixture.
                let msg = format!("{e:#}");
                assert!(
                    msg.contains("no usable record samples"),
                    "unexpected error: {msg}"
                );
            }
        }
    }
}
