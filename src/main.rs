//! open-gait — real-time running gait analysis.
//!
//! Captures a camera stream, runs pose estimation, computes biomechanics for
//! side / front / back views, and streams JSON (+ optional JPEG) to a local
//! WebSocket dashboard. The dashboard can switch viewpoint at runtime.

mod biomechanics;
mod calibration;
mod camera;
mod demo;
mod filter;
mod fit;
mod pose;
// COCO helpers are only reachable through the `onnx` backends (and tests).
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
mod pose_backend;
#[cfg_attr(not(feature = "onnx"), allow(dead_code, unused_imports))]
mod pose_coco;
mod preview;
mod video;
mod view;

use crate::biomechanics::GaitTracker;
use crate::calibration::{Calibration, Facing};
use crate::camera::{list_cameras, open_capture, CaptureConfig};
use crate::filter::{LandmarkFilter, OneEuroParams};
use crate::fit::{FitComparator, FitSeries};
use crate::pose::open_estimator;
use crate::pose_backend::PoseBackendKind;
use crate::preview::encode_preview_jpeg;
use crate::view::CameraView;
use anyhow::{Context, Result};
use clap::Parser;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::broadcast;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(name = "open-gait", about = "Real-time running gait analysis")]
struct Args {
    /// Camera device index (used with `--live` / `--features camera`).
    #[arg(long, default_value_t = 0)]
    device: u32,

    /// Capture width in pixels.
    #[arg(long, default_value_t = 1280)]
    width: u32,

    /// Capture height in pixels.
    #[arg(long, default_value_t = 720)]
    height: u32,

    /// Target capture frame rate.
    #[arg(long, default_value_t = 60)]
    fps: u32,

    /// Prefer a live camera instead of the synthetic source.
    #[arg(long)]
    live: bool,

    /// Offline video file (mp4/mov/…) decoded via ffmpeg — batch analysis.
    #[arg(long, value_name = "PATH", conflicts_with = "live")]
    video: Option<PathBuf>,

    /// Pace `--video` to its native FPS (default: decode as fast as possible).
    #[arg(long)]
    realtime: bool,

    /// Garmin / ANT+ `.fit` activity to compare against camera/video cadence.
    #[arg(long, value_name = "PATH")]
    fit: Option<PathBuf>,

    /// Seconds added to camera/video time when sampling the FIT series.
    #[arg(long, default_value_t = 0.0)]
    fit_offset_secs: f64,

    /// List available camera devices and exit (requires `--features camera`).
    #[arg(long)]
    list_cameras: bool,

    /// Scripted synthetic demo reel (default when not using `--live` / `--video` / `--model`).
    /// Cycles steady → overstride → high cadence → lean → frontal form.
    #[arg(long, conflicts_with_all = ["live", "video", "model"])]
    demo: bool,

    /// Pose backend: blazepose (default) | movenet | yolo.
    #[arg(long, default_value = "blazepose", value_parser = parse_with(PoseBackendKind::parse, "blazepose|movenet|yolo"))]
    backend: PoseBackendKind,

    /// Path to landmark ONNX (`--features onnx`).
    /// BlazePose / MoveNet Lightning / YOLOv8n-pose depending on `--backend`.
    #[arg(long)]
    model: Option<String>,

    /// Optional BlazePose person detector ONNX (ignored for movenet/yolo).
    /// Defaults to `pose_detection.onnx` next to `--model` when present.
    #[arg(long)]
    detector: Option<String>,

    /// Disable the One Euro landmark temporal filter.
    #[arg(long)]
    no_filter: bool,

    /// One Euro minimum cutoff (Hz). Lower = smoother when still.
    #[arg(long, default_value_t = 1.0)]
    filter_min_cutoff: f32,

    /// One Euro speed coefficient per px/s (higher = less lag when moving).
    #[arg(long, default_value_t = 0.1)]
    filter_beta: f32,

    /// Camera viewpoint: side | front | back (overridable from the web UI).
    #[arg(long, default_value = "side", value_parser = parse_with(CameraView::parse, "side|front|back"))]
    view: CameraView,

    /// Runner facing direction for side view: left | right | auto.
    #[arg(long, default_value = "auto", value_parser = parse_with(Facing::parse, "left|right|auto"))]
    facing: Facing,

    /// Known runner height in centimetres (enables overstride / crossover in cm).
    /// The demo assumes 175 when omitted.
    #[arg(long)]
    height_cm: Option<f32>,

    /// JPEG preview stream rate over WebSocket (0 = off).
    #[arg(long, default_value_t = 12)]
    preview_fps: u32,

    /// Max width of JPEG preview frames.
    #[arg(long, default_value_t = 640)]
    preview_width: u32,

    /// JPEG quality 1–100.
    #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u8).range(1..=100))]
    preview_quality: u8,

    /// Cadence / strike rolling window in seconds.
    #[arg(long, default_value_t = 5.0)]
    window_secs: f64,

    /// Also emit one JSON object per line on stdout (never includes JPEG).
    #[arg(long, default_value_t = false)]
    stdout_json: bool,

    /// Bind address for the metrics WebSocket server.
    #[arg(long, default_value = "127.0.0.1:8080")]
    ws_addr: SocketAddr,

    /// Disable the WebSocket server (stdout only).
    #[arg(long)]
    no_ws: bool,
}

/// Clap value parser built from one of the module `parse` helpers (keeps aliases like `s`, `rear`).
fn parse_with<T>(
    parse: fn(&str) -> Option<T>,
    expected: &'static str,
) -> impl Fn(&str) -> Result<T, String> + Clone {
    move |s| parse(s).ok_or_else(|| format!("expected one of {expected}"))
}

/// Where frames come from (reported to the dashboard).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum SourceKind {
    Demo,
    Live,
    Video,
}

/// Live session knobs shared between the WS server and the capture pipeline.
#[derive(Debug, Clone)]
struct SessionConfig {
    /// Shared with synthetic camera/pose so dashboard `set_view` updates the figure.
    view: Arc<Mutex<CameraView>>,
    facing: Facing,
    /// When false, JPEG frames are not encoded or sent over WebSocket.
    preview_enabled: bool,
    source: SourceKind,
    backend: PoseBackendKind,
    /// True when landmarks come from a real model (not the scripted figure).
    model_loaded: bool,
}

/// Envelope sent to dashboards over WebSocket / stdout.
#[derive(Debug, Clone, Serialize)]
struct MetricsMessage {
    #[serde(rename = "type")]
    kind: &'static str,
    metrics: biomechanics::GaitMetrics,
    frame_width: u32,
    frame_height: u32,
    view: CameraView,
    facing: Facing,
    cm_per_px: Option<f32>,
    /// Smoothed end-to-end pipeline throughput (frames / s).
    processing_fps: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    fit: Option<fit::FitCompare>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frame: Option<String>,
}

/// Client → server commands (from the Open Gait Dashboard).
#[derive(Debug, Deserialize)]
struct ClientCommand {
    #[serde(rename = "type")]
    kind: String,
    view: Option<String>,
    facing: Option<String>,
    /// Enable / disable JPEG video preview over WebSocket.
    preview: Option<bool>,
}

/// Everything the capture / inference thread needs.
struct PipelineOptions {
    capture: CaptureConfig,
    live: bool,
    video: Option<PathBuf>,
    video_realtime: bool,
    model: Option<String>,
    detector: Option<String>,
    backend: PoseBackendKind,
    fit_series: Option<FitSeries>,
    height_cm: Option<f32>,
    window_secs: f64,
    stdout_json: bool,
    preview_fps: u32,
    preview_width: u32,
    preview_quality: u8,
    filter: Option<OneEuroParams>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "open_gait=info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    let args = Args::parse();

    if args.list_cameras {
        let cams = list_cameras()?;
        println!("Available cameras:");
        for cam in cams {
            let description = if cam.description.is_empty() {
                "—"
            } else {
                &cam.description
            };
            println!("  [{}] {} — {}", cam.index, cam.name, description);
        }
        println!("\nUse: --live --device <index>");
        return Ok(());
    }

    let source = if args.live {
        SourceKind::Live
    } else if args.video.is_some() {
        SourceKind::Video
    } else {
        SourceKind::Demo
    };
    let synthetic_pose = args.model.is_none();
    if source == SourceKind::Demo && synthetic_pose {
        info!(
            "synthetic demo reel enabled (70s cycle: steady → overstride → high-cadence → lean → frontal-form → recovery)"
        );
    }
    info!("pose backend = {}", args.backend.as_str());

    // The demo runner is scripted at a nominal stature; real footage needs `--height-cm`.
    let height_cm = args
        .height_cm
        .or((source == SourceKind::Demo && synthetic_pose).then_some(175.0));
    if height_cm.is_none() {
        info!("no --height-cm: overstride / crossover reported in pixels only");
    }

    let view_slot = Arc::new(Mutex::new(args.view));
    let session = Arc::new(Mutex::new(SessionConfig {
        view: Arc::clone(&view_slot),
        facing: args.facing,
        preview_enabled: args.preview_fps > 0,
        source,
        backend: args.backend,
        model_loaded: !synthetic_pose,
    }));

    let fit_series = args
        .fit
        .as_ref()
        .map(|path| FitSeries::load(path, args.fit_offset_secs))
        .transpose()?;

    let (tx, _) = broadcast::channel::<String>(256);

    if !args.no_ws {
        // Bind up front so a busy port is a startup error, not a background warning.
        let listener = TcpListener::bind(args.ws_addr)
            .await
            .with_context(|| format!("bind metrics websocket on {}", args.ws_addr))?;
        let tx_ws = tx.clone();
        let session_ws = Arc::clone(&session);
        tokio::spawn(async move {
            if let Err(e) = run_ws_server(listener, tx_ws, session_ws).await {
                warn!("websocket server stopped: {e:#}");
            }
        });
        info!("metrics websocket listening on ws://{}", args.ws_addr);
    }

    let opts = PipelineOptions {
        capture: CaptureConfig {
            width: args.width,
            height: args.height,
            fps: args.fps,
            device_index: args.device,
        },
        live: args.live,
        video: args.video,
        video_realtime: args.realtime,
        model: args.model,
        detector: args.detector,
        backend: args.backend,
        fit_series,
        height_cm,
        window_secs: args.window_secs,
        stdout_json: args.stdout_json,
        preview_fps: args.preview_fps,
        preview_width: args.preview_width,
        preview_quality: args.preview_quality,
        filter: (!args.no_filter).then_some(OneEuroParams {
            min_cutoff: args.filter_min_cutoff,
            beta: args.filter_beta,
            ..OneEuroParams::default()
        }),
    };

    // Ctrl+C asks the pipeline to wrap up (FIT summary, flush); a second one exits.
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = Arc::clone(&stop);
        tokio::spawn(async move {
            while tokio::signal::ctrl_c().await.is_ok() {
                if stop.swap(true, Ordering::SeqCst) {
                    std::process::exit(130);
                }
                info!("stopping… (Ctrl+C again to force)");
            }
        });
    }

    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let tx_pipe = tx.clone();
    let stop_pipe = Arc::clone(&stop);
    std::thread::Builder::new()
        .name("gait-pipeline".into())
        .spawn(move || {
            let result = run_pipeline(opts, session, view_slot, tx_pipe, &stop_pipe);
            let _ = done_tx.send(result);
        })?;

    let result = done_rx
        .await
        .unwrap_or_else(|_| Err(anyhow::anyhow!("pipeline thread panicked")));

    // Give connected dashboards a moment to receive the final frames / summary.
    if tx.receiver_count() > 0 {
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    result
}

fn run_pipeline(
    opts: PipelineOptions,
    session: Arc<Mutex<SessionConfig>>,
    view_slot: Arc<Mutex<CameraView>>,
    tx: broadcast::Sender<String>,
    stop: &AtomicBool,
) -> Result<()> {
    let is_video = opts.video.is_some();
    let synthetic_source = !opts.live && !is_video;
    let mut source = open_capture(
        opts.capture,
        opts.live,
        opts.video,
        opts.video_realtime,
        Arc::clone(&view_slot),
    )?;
    let mut estimator = open_estimator(
        opts.model.as_deref(),
        opts.detector.as_deref(),
        Arc::clone(&view_slot),
        opts.backend,
    )?;
    let mut tracker = GaitTracker::new(opts.window_secs);
    let mut landmark_filter = match opts.filter {
        Some(params) => LandmarkFilter::new(params),
        None => LandmarkFilter::disabled(),
    };
    let mut fit_cmp = FitComparator::new(opts.fit_series);

    let initial_facing = session.lock().unwrap().facing;
    let mut calibration = Calibration::new(initial_facing, opts.height_cm);

    let preview_period =
        (opts.preview_fps > 0).then(|| Duration::from_secs_f64(1.0 / opts.preview_fps as f64));
    let mut next_preview = Instant::now();
    let mut last_phase = demo::phase_at(0.0);
    let mut last_frame_at: Option<Instant> = None;
    let mut processing_fps = 0.0f32;
    let mut stdout = std::io::stdout().lock();

    info!(
        "pipeline started ({}x{} @ {} FPS, source={:?}, view={:?}, facing={:?}, preview_fps={}, filter={}, fit={})",
        source.config().width,
        source.config().height,
        source.config().fps,
        session.lock().unwrap().source,
        *view_slot.lock().unwrap(),
        initial_facing,
        opts.preview_fps,
        landmark_filter.is_enabled(),
        fit_cmp.is_active(),
    );

    while !stop.load(Ordering::Relaxed) {
        let Some(frame) = source.next_frame()? else {
            break;
        };
        let (view, facing, preview_on) = {
            let s = session.lock().unwrap();
            let view = *s.view.lock().unwrap();
            (view, s.facing, s.preview_enabled)
        };
        calibration.facing = facing;

        let mut pose = estimator.estimate(&frame)?;
        landmark_filter.apply(&mut pose);

        if synthetic_source {
            let phase = demo::phase_at(pose.timestamp_secs);
            if phase != last_phase {
                info!("demo phase → {}", phase.label());
                last_phase = phase;
            }
        }
        if pose.person_detected {
            calibration.update(&pose);
        }
        let metrics = tracker.update(&pose, Some(&calibration), view);
        let fit = fit_cmp.compare(metrics.timestamp_secs, metrics.cadence_spm);

        let now = Instant::now();
        if let Some(prev) = last_frame_at.replace(now) {
            let inst = 1.0 / (now - prev).as_secs_f32().max(1e-4);
            processing_fps = if processing_fps == 0.0 {
                inst
            } else {
                processing_fps + 0.05 * (inst - processing_fps)
            };
        }

        // Skip JPEG work entirely when nobody is watching.
        let include_preview = preview_on
            && tx.receiver_count() > 0
            && preview_period.is_some_and(|p| {
                if now >= next_preview {
                    next_preview = now + p;
                    true
                } else {
                    false
                }
            });
        let frame_b64 = if include_preview {
            encode_preview_jpeg(&frame, opts.preview_width, opts.preview_quality)
                .map_err(|e| warn!("preview jpeg failed: {e:#}"))
                .ok()
        } else {
            None
        };

        let mut msg = MetricsMessage {
            kind: "gait_metrics",
            metrics,
            frame_width: frame.width,
            frame_height: frame.height,
            view,
            facing: calibration.resolved_facing,
            cm_per_px: calibration.cm_per_px,
            processing_fps,
            fit,
            frame: None,
        };

        if opts.stdout_json {
            writeln!(stdout, "{}", serde_json::to_string(&msg)?)?;
        }
        if tx.receiver_count() > 0 {
            msg.frame = frame_b64;
            let _ = tx.send(serde_json::to_string(&msg)?);
        }
    }

    if let Some(summary) = fit_cmp.summary() {
        info!(
            "FIT compare done: frames={} mean|Δcadence|={:?} SPM (camera mean={:?}, fit mean={:?})",
            summary.compared_frames,
            summary.mean_abs_cadence_delta_spm,
            summary.mean_camera_cadence_spm,
            summary.mean_fit_cadence_spm,
        );
        let envelope = serde_json::json!({
            "type": "fit_summary",
            "summary": summary,
        });
        if opts.stdout_json {
            writeln!(stdout, "{envelope}")?;
        }
        let _ = tx.send(envelope.to_string());
    }

    if is_video && !stop.load(Ordering::Relaxed) {
        info!("video ended — pipeline complete");
    }
    Ok(())
}

async fn run_ws_server(
    listener: TcpListener,
    tx: broadcast::Sender<String>,
    session: Arc<Mutex<SessionConfig>>,
) -> Result<()> {
    loop {
        let (stream, peer) = listener.accept().await?;
        info!("websocket client connected: {peer}");
        let tx = tx.clone();
        let session = Arc::clone(&session);
        tokio::spawn(async move {
            match handle_client(stream, tx, session).await {
                Err(e) if !is_disconnect(&e) => warn!("websocket client {peer} error: {e:#}"),
                _ => info!("websocket client disconnected: {peer}"),
            }
        });
    }
}

/// Closed tabs / dropped sockets are routine, not errors.
fn is_disconnect(e: &anyhow::Error) -> bool {
    use tokio_tungstenite::tungstenite::{error::ProtocolError, Error};
    matches!(
        e.downcast_ref::<Error>(),
        Some(
            Error::ConnectionClosed
                | Error::AlreadyClosed
                | Error::Io(_)
                | Error::Protocol(ProtocolError::ResetWithoutClosingHandshake)
        )
    )
}

fn session_message(session: &Mutex<SessionConfig>) -> String {
    let s = session.lock().unwrap();
    serde_json::json!({
        "type": "session",
        "view": *s.view.lock().unwrap(),
        "facing": s.facing,
        "preview": s.preview_enabled,
        "source": s.source,
        "backend": s.backend.as_str(),
        "model_loaded": s.model_loaded,
    })
    .to_string()
}

async fn handle_client(
    stream: TcpStream,
    tx: broadcast::Sender<String>,
    session: Arc<Mutex<SessionConfig>>,
) -> Result<()> {
    let ws = accept_async(stream).await?;
    let (mut sink, mut incoming) = ws.split();
    let mut rx = tx.subscribe();

    // Tell the client the current session knobs on connect.
    sink.send(Message::Text(session_message(&session).into()))
        .await?;

    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(json) => sink.send(Message::Text(json.into())).await?,
                    // Slow client: skip ahead rather than buffering stale frames.
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            client = incoming.next() => {
                match client {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Text(text))) => {
                        if apply_client_command(&text, &session) {
                            // Keep every open dashboard in sync with the new knobs.
                            let _ = tx.send(session_message(&session));
                        }
                    }
                    Some(Ok(_)) => {}
                    Some(Err(e)) => return Err(e.into()),
                }
            }
        }
    }
    Ok(())
}

/// Apply a dashboard command; returns true when the session changed.
fn apply_client_command(text: &str, session: &Mutex<SessionConfig>) -> bool {
    let Ok(cmd) = serde_json::from_str::<ClientCommand>(text) else {
        return false;
    };
    if !matches!(cmd.kind.as_str(), "set_view" | "set_config" | "set_preview") {
        return false;
    }
    let mut s = session.lock().unwrap();
    let mut changed = false;
    if let Some(v) = cmd.view.as_deref().and_then(CameraView::parse) {
        let mut view = s.view.lock().unwrap();
        if *view != v {
            info!("session view → {}", v.as_str());
            *view = v;
            changed = true;
        }
    }
    if let Some(f) = cmd.facing.as_deref().and_then(Facing::parse) {
        if s.facing != f {
            info!("session facing → {f:?}");
            s.facing = f;
            changed = true;
        }
    }
    if let Some(preview) = cmd.preview {
        if s.preview_enabled != preview {
            info!("session preview → {preview}");
            s.preview_enabled = preview;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Mutex<SessionConfig> {
        Mutex::new(SessionConfig {
            view: Arc::new(Mutex::new(CameraView::Side)),
            facing: Facing::Auto,
            preview_enabled: true,
            source: SourceKind::Demo,
            backend: PoseBackendKind::BlazePose,
            model_loaded: false,
        })
    }

    #[test]
    fn client_commands_update_session() {
        let s = session();
        assert!(apply_client_command(
            r#"{"type":"set_view","view":"back"}"#,
            &s
        ));
        assert_eq!(*s.lock().unwrap().view.lock().unwrap(), CameraView::Back);
        // Same value again is not a change.
        assert!(!apply_client_command(
            r#"{"type":"set_view","view":"back"}"#,
            &s
        ));
        assert!(apply_client_command(
            r#"{"type":"set_preview","preview":false}"#,
            &s
        ));
        assert!(!s.lock().unwrap().preview_enabled);
        assert!(!apply_client_command(
            r#"{"type":"nope","view":"front"}"#,
            &s
        ));
        assert!(!apply_client_command("not json", &s));
    }

    #[test]
    fn cli_accepts_aliases_and_rejects_conflicts() {
        let a =
            Args::try_parse_from(["open-gait", "--view", "rear", "--backend", "yolov8"]).unwrap();
        assert_eq!(a.view, CameraView::Back);
        assert_eq!(a.backend, PoseBackendKind::YoloPose);
        assert!(Args::try_parse_from(["open-gait", "--view", "diagonal"]).is_err());
        assert!(Args::try_parse_from(["open-gait", "--live", "--video", "x.mp4"]).is_err());
        assert!(Args::try_parse_from(["open-gait", "--preview-quality", "0"]).is_err());
    }
}
