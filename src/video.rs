//! Offline video file input via `ffmpeg` / `ffprobe` (system binaries).
//!
//! Requires ffmpeg on `PATH`. Frames are decoded as RGB24 into the same
//! [`Frame`](crate::camera::Frame) type used by live / synthetic capture.

use crate::camera::{CaptureConfig, Frame, FrameSource};
use anyhow::{bail, Context, Result};
use std::io::{Read, BufReader};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

/// Probe + decode a video file as an RGB frame stream.
pub struct VideoFileSource {
    config: CaptureConfig,
    child: Child,
    stdout: BufReader<ChildStdout>,
    frame_index: u64,
    started: Instant,
    frame_bytes: usize,
    period: Duration,
    next_due: Instant,
    realtime: bool,
}

#[derive(Debug, Clone)]
pub struct VideoProbe {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

impl VideoFileSource {
    /// Open `path` for decoding. When `realtime` is true, frames are paced to
    /// the source FPS; otherwise they are emitted as fast as ffmpeg produces them.
    pub fn open(path: impl AsRef<Path>, realtime: bool) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.is_file() {
            bail!("video file not found: {}", path.display());
        }
        ensure_ffmpeg()?;
        let probe = probe_video(&path)?;
        let width = probe.width;
        let height = probe.height;
        let fps = probe.fps.clamp(1.0, 120.0);
        let config = CaptureConfig {
            width,
            height,
            fps: fps.round() as u32,
            device_index: 0,
        };
        let frame_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .context("video frame size overflow")?;

        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
            ])
            .arg(&path)
            .args([
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-an",
                "-sn",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context(
                "failed to start ffmpeg — install ffmpeg and ensure it is on PATH \
                 (macOS: brew install ffmpeg)",
            )?;

        let stdout = child
            .stdout
            .take()
            .context("ffmpeg stdout missing")?;
        let now = Instant::now();
        let period = Duration::from_secs_f64(1.0 / fps);

        info_open(&path, &probe, realtime);

        Ok(Self {
            config,
            child,
            stdout: BufReader::with_capacity(frame_bytes.min(1 << 20), stdout),
            frame_index: 0,
            started: now,
            frame_bytes,
            period,
            next_due: now,
            realtime,
        })
    }
}

fn info_open(path: &Path, probe: &VideoProbe, realtime: bool) {
    tracing::info!(
        "video source {} ({}x{} @ {:.2} FPS, realtime={realtime})",
        path.display(),
        probe.width,
        probe.height,
        probe.fps
    );
}

impl FrameSource for VideoFileSource {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        if self.realtime {
            let now = Instant::now();
            if now < self.next_due {
                std::thread::sleep(self.next_due.saturating_duration_since(now));
            }
            self.next_due += self.period;
        }

        let mut data = vec![0u8; self.frame_bytes];
        match self.stdout.read_exact(&mut data) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                let _ = self.child.wait();
                return Ok(None);
            }
            Err(e) => return Err(e).context("reading ffmpeg RGB frame"),
        }

        let t = self.frame_index as f64 / self.config.fps.max(1) as f64;
        let frame = Frame {
            width: self.config.width,
            height: self.config.height,
            data,
            frame_index: self.frame_index,
            timestamp: self.started + Duration::from_secs_f64(t),
        };
        self.frame_index += 1;
        Ok(Some(frame))
    }

    fn config(&self) -> &CaptureConfig {
        &self.config
    }
}

impl Drop for VideoFileSource {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn ensure_ffmpeg() -> Result<()> {
    for bin in ["ffmpeg", "ffprobe"] {
        let ok = Command::new(bin)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            bail!(
                "`{bin}` not found on PATH. Install ffmpeg to use --video \
                 (macOS: brew install ffmpeg)."
            );
        }
    }
    Ok(())
}

/// Probe width / height / FPS with ffprobe.
pub fn probe_video(path: &Path) -> Result<VideoProbe> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("failed to run ffprobe")?;
    if !output.status.success() {
        bail!(
            "ffprobe failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    parse_ffprobe_json(&output.stdout)
}

fn parse_ffprobe_json(bytes: &[u8]) -> Result<VideoProbe> {
    let v: serde_json::Value =
        serde_json::from_slice(bytes).context("ffprobe JSON parse failed")?;
    let stream = v
        .get("streams")
        .and_then(|s| s.as_array())
        .and_then(|a| a.first())
        .context("ffprobe: no video stream")?;
    let width = stream
        .get("width")
        .and_then(|w| w.as_u64())
        .context("ffprobe: missing width")? as u32;
    let height = stream
        .get("height")
        .and_then(|h| h.as_u64())
        .context("ffprobe: missing height")? as u32;
    let rate = stream
        .get("avg_frame_rate")
        .or_else(|| stream.get("r_frame_rate"))
        .and_then(|r| r.as_str())
        .unwrap_or("30/1");
    let fps = parse_rate(rate).unwrap_or(30.0);
    if width == 0 || height == 0 {
        bail!("ffprobe returned zero-sized frame");
    }
    Ok(VideoProbe { width, height, fps })
}

fn parse_rate(s: &str) -> Option<f64> {
    if let Some((a, b)) = s.split_once('/') {
        let num: f64 = a.parse().ok()?;
        let den: f64 = b.parse().ok()?;
        if den == 0.0 {
            return None;
        }
        Some(num / den)
    } else {
        s.parse().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rate_fraction() {
        assert!((parse_rate("30000/1001").unwrap() - 29.97).abs() < 0.01);
        assert!((parse_rate("60/1").unwrap() - 60.0).abs() < 1e-6);
        assert!((parse_rate("24").unwrap() - 24.0).abs() < 1e-6);
    }

    #[test]
    fn parse_ffprobe_sample() {
        let json = br#"{
          "streams": [
            {"width": 1280, "height": 720, "avg_frame_rate": "30/1", "r_frame_rate": "30/1"}
          ]
        }"#;
        let p = parse_ffprobe_json(json).unwrap();
        assert_eq!(p.width, 1280);
        assert_eq!(p.height, 720);
        assert!((p.fps - 30.0).abs() < 1e-6);
    }
}
