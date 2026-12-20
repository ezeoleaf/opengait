import { useCallback, useEffect, useRef, useState } from 'react'
import type {
  CameraView,
  ConnectionStatus,
  FitCompare,
  FitSummary,
  GaitMetrics,
  MetricHistoryPoint,
  MetricsMessage,
  RecordedFrame,
  SessionInfo,
} from '../types/gait'
import { metricHistoryFromGait, toDataUrl } from '../lib/metrics'

const DEFAULT_URL = 'ws://127.0.0.1:8080'
const MAX_HISTORY = 300
const MAX_RECORD_SECS = 30
const PREVIEW_STORAGE_KEY = 'open-gait.preview'
const RECONNECT_MIN_MS = 1000
const RECONNECT_MAX_MS = 8000
/** Flush cadence while the tab is hidden (requestAnimationFrame is paused). */
const HIDDEN_FLUSH_MS = 250

function readStoredPreview(): boolean {
  try {
    const v = localStorage.getItem(PREVIEW_STORAGE_KEY)
    if (v === '0' || v === 'false') return false
  } catch {
    // ignore
  }
  return true
}

/** `?ws=ws://host:port` overrides the backend URL (e.g. a second machine). */
export function resolveWsUrl(fallback = DEFAULT_URL): string {
  const requested = new URLSearchParams(window.location.search).get('ws')
  if (!requested) return fallback
  try {
    const parsed = new URL(requested)
    if (parsed.protocol === 'ws:' || parsed.protocol === 'wss:') return parsed.toString()
  } catch {
    // fall through
  }
  console.warn(`Ignoring invalid ?ws=${requested}; using ${fallback}`)
  return fallback
}

function capped<T>(prev: T[], add: T[], limit: number): T[] {
  if (!add.length) return prev
  const next = prev.concat(add)
  return next.length > limit ? next.slice(next.length - limit) : next
}

export interface GaitStreamOptions {
  url?: string
  /** Rolling buffer length for sparkline / trend charts. */
  historyLimit?: number
  autoConnect?: boolean
}

export interface GaitStreamState {
  url: string
  status: ConnectionStatus
  latest: GaitMetrics | null
  frameDataUrl: string | null
  frameWidth: number
  frameHeight: number
  view: CameraView
  /** When false, backend stops sending JPEG frames (skeleton-only UI). */
  previewEnabled: boolean
  facing: 'left' | 'right' | 'auto' | null
  cmPerPx: number | null
  processingFps: number | null
  session: SessionInfo | null
  fit: FitCompare | null
  fitSummary: FitSummary | null
  cadenceHistory: Array<{ t: number; spm: number }>
  metricHistory: MetricHistoryPoint[]
  recording: boolean
  recorded: RecordedFrame[]
  contactFrames: number[]
  error: string | null
  connect: () => void
  disconnect: () => void
  setView: (view: CameraView) => void
  setPreviewEnabled: (enabled: boolean) => void
  startRecording: () => void
  stopRecording: () => void
  clearRecording: () => void
}

export function useGaitStream(options: GaitStreamOptions = {}): GaitStreamState {
  const url = options.url ?? DEFAULT_URL
  const historyLimit = options.historyLimit ?? MAX_HISTORY
  const autoConnect = options.autoConnect ?? true

  const [status, setStatus] = useState<ConnectionStatus>(autoConnect ? 'connecting' : 'closed')
  const [latest, setLatest] = useState<GaitMetrics | null>(null)
  const [frameDataUrl, setFrameDataUrl] = useState<string | null>(null)
  const [frameWidth, setFrameWidth] = useState(1280)
  const [frameHeight, setFrameHeight] = useState(720)
  const [view, setViewState] = useState<CameraView>('side')
  const [previewEnabled, setPreviewState] = useState<boolean>(readStoredPreview)
  const [facing, setFacing] = useState<'left' | 'right' | 'auto' | null>(null)
  const [cmPerPx, setCmPerPx] = useState<number | null>(null)
  const [processingFps, setProcessingFps] = useState<number | null>(null)
  const [session, setSession] = useState<SessionInfo | null>(null)
  const [fit, setFit] = useState<FitCompare | null>(null)
  const [fitSummary, setFitSummary] = useState<FitSummary | null>(null)
  const [cadenceHistory, setCadenceHistory] = useState<Array<{ t: number; spm: number }>>([])
  const [metricHistory, setMetricHistory] = useState<MetricHistoryPoint[]>([])
  const [recording, setRecording] = useState(false)
  const [recorded, setRecorded] = useState<RecordedFrame[]>([])
  const [contactFrames, setContactFrames] = useState<number[]>([])
  const [error, setError] = useState<string | null>(null)

  const wsRef = useRef<WebSocket | null>(null)
  /** True after an explicit disconnect / unmount — suppresses auto-reconnect. */
  const closedByUserRef = useRef(!autoConnect)
  const reconnectTimer = useRef<number | null>(null)
  const backoffRef = useRef(RECONNECT_MIN_MS)
  const previewRef = useRef(previewEnabled)
  const recordingRef = useRef(false)
  const recordStartRef = useRef<number | null>(null)
  const recordedRef = useRef<RecordedFrame[]>([])
  const lastImageRef = useRef<string | undefined>(undefined)
  const queueRef = useRef<MetricsMessage[]>([])
  const flushScheduled = useRef(false)
  /** Latest `openSocket`, so the reconnect timer can call it without self-reference. */
  const reopenRef = useRef<() => void>(() => {})

  const applySession = useCallback((msg: MetricsMessage) => {
    if (msg.view) setViewState(msg.view)
    if (msg.facing) setFacing(msg.facing)
    if (msg.source) {
      setSession({
        source: msg.source,
        backend: msg.backend ?? 'blazepose',
        modelLoaded: msg.model_loaded ?? false,
      })
    }
  }, [])

  /**
   * Apply every metrics message received since the last flush. All messages
   * feed history / recording (so single-frame foot contacts are never lost);
   * only the newest drives the live view.
   */
  const flush = useCallback(() => {
    flushScheduled.current = false
    const batch = queueRef.current
    queueRef.current = []
    if (!batch.length) return

    const last = batch[batch.length - 1]
    const m = last.metrics!
    setLatest(m)
    setViewState(last.view ?? m.view ?? 'side')
    if (last.frame_width && last.frame_height) {
      setFrameWidth(last.frame_width)
      setFrameHeight(last.frame_height)
    }
    if (last.facing) setFacing(last.facing)
    if (last.cm_per_px != null) setCmPerPx(last.cm_per_px)
    if (last.processing_fps != null) setProcessingFps(last.processing_fps)
    setFit(last.fit ?? null)

    const withFrame = [...batch].reverse().find((msg) => msg.frame)
    if (!previewRef.current) setFrameDataUrl(null)
    else if (withFrame?.frame) setFrameDataUrl(toDataUrl(withFrame.frame))

    const metrics = batch.map((msg) => msg.metrics!)
    setCadenceHistory((prev) =>
      capped(
        prev,
        metrics.flatMap((g) => (g.cadence_spm != null ? [{ t: g.timestamp_secs, spm: g.cadence_spm }] : [])),
        historyLimit,
      ),
    )
    setMetricHistory((prev) => capped(prev, metrics.map(metricHistoryFromGait), historyLimit))

    if (!recordingRef.current) return
    const added: RecordedFrame[] = []
    const contacts: number[] = []
    for (const msg of batch) {
      const g = msg.metrics!
      const start = (recordStartRef.current ??= g.timestamp_secs)
      if (g.timestamp_secs - start >= MAX_RECORD_SECS) {
        recordingRef.current = false
        setRecording(false)
        break
      }
      // Carry the latest JPEG forward so slow-mo playback never blanks between previews.
      if (previewRef.current && msg.frame) lastImageRef.current = toDataUrl(msg.frame)
      if (g.left_foot_strike || g.right_foot_strike) {
        contacts.push(recordedRef.current.length + added.length)
      }
      added.push({ metrics: g, frameDataUrl: previewRef.current ? lastImageRef.current : undefined })
    }
    if (added.length) {
      recordedRef.current = recordedRef.current.concat(added)
      setRecorded(recordedRef.current)
    }
    if (contacts.length) setContactFrames((prev) => prev.concat(contacts))
  }, [historyLimit])

  const enqueue = useCallback(
    (msg: MetricsMessage) => {
      queueRef.current.push(msg)
      if (flushScheduled.current) return
      flushScheduled.current = true
      if (document.hidden) window.setTimeout(flush, HIDDEN_FLUSH_MS)
      else requestAnimationFrame(flush)
    },
    [flush],
  )

  const clearReconnect = () => {
    if (reconnectTimer.current != null) {
      window.clearTimeout(reconnectTimer.current)
      reconnectTimer.current = null
    }
  }

  const openSocket = useCallback(() => {
    clearReconnect()
    // `url` is validated by resolveWsUrl, so the constructor does not throw.
    const ws = new WebSocket(url)
    wsRef.current = ws
    // Every handler ignores events from a socket that has since been replaced
    // (React StrictMode remounts, manual reconnects).
    const current = () => wsRef.current === ws

    ws.onopen = () => {
      if (!current()) return
      backoffRef.current = RECONNECT_MIN_MS
      setStatus('open')
      setError(null)
      setFitSummary(null)
      // Sync stored privacy preference so the backend stops JPEG encode if off.
      ws.send(JSON.stringify({ type: 'set_preview', preview: previewRef.current }))
    }
    ws.onerror = () => {
      if (!current()) return
      setError(`Cannot reach ${url}`)
    }
    ws.onclose = () => {
      if (!current()) return
      wsRef.current = null
      setFit(null)
      if (closedByUserRef.current) {
        setStatus('closed')
        return
      }
      setStatus('connecting')
      const delay = backoffRef.current
      backoffRef.current = Math.min(delay * 2, RECONNECT_MAX_MS)
      reconnectTimer.current = window.setTimeout(() => reopenRef.current(), delay)
    }
    ws.onmessage = (ev) => {
      if (!current() || typeof ev.data !== 'string') return
      let msg: MetricsMessage
      try {
        msg = JSON.parse(ev.data) as MetricsMessage
      } catch {
        return // ignore malformed frames
      }
      if (msg.type === 'session') applySession(msg)
      else if (msg.type === 'fit_summary') setFitSummary(msg.summary ?? null)
      else if (msg.type === 'gait_metrics' && msg.metrics) enqueue(msg)
    }
  }, [applySession, enqueue, url])

  useEffect(() => {
    reopenRef.current = openSocket
  }, [openSocket])

  const disconnect = useCallback(() => {
    closedByUserRef.current = true
    clearReconnect()
    const ws = wsRef.current
    wsRef.current = null
    ws?.close()
    setStatus('closed')
  }, [])

  const connect = useCallback(() => {
    closedByUserRef.current = false
    backoffRef.current = RECONNECT_MIN_MS
    wsRef.current?.close()
    setError(null)
    setStatus('connecting')
    openSocket()
  }, [openSocket])

  useEffect(() => {
    if (!autoConnect) return
    closedByUserRef.current = false
    openSocket()
    return () => {
      closedByUserRef.current = true
      clearReconnect()
      const ws = wsRef.current
      wsRef.current = null
      ws?.close()
    }
  }, [autoConnect, openSocket])

  const send = (payload: object) => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload))
  }

  const setView = useCallback((next: CameraView) => {
    setViewState(next)
    send({ type: 'set_view', view: next })
  }, [])

  const setPreviewEnabled = useCallback((enabled: boolean) => {
    setPreviewState(enabled)
    previewRef.current = enabled
    try {
      localStorage.setItem(PREVIEW_STORAGE_KEY, enabled ? '1' : '0')
    } catch {
      // ignore
    }
    if (!enabled) setFrameDataUrl(null)
    send({ type: 'set_preview', preview: enabled })
  }, [])

  const resetRecording = useCallback((active: boolean) => {
    recordingRef.current = active
    recordStartRef.current = null
    recordedRef.current = []
    lastImageRef.current = undefined
    setRecording(active)
    setRecorded([])
    setContactFrames([])
  }, [])

  const startRecording = useCallback(() => resetRecording(true), [resetRecording])
  const clearRecording = useCallback(() => resetRecording(false), [resetRecording])
  const stopRecording = useCallback(() => {
    recordingRef.current = false
    setRecording(false)
  }, [])

  return {
    url,
    status,
    latest,
    frameDataUrl,
    frameWidth,
    frameHeight,
    view,
    previewEnabled,
    facing,
    cmPerPx,
    processingFps,
    session,
    fit,
    fitSummary,
    cadenceHistory,
    metricHistory,
    recording,
    recorded,
    contactFrames,
    error,
    connect,
    disconnect,
    setView,
    setPreviewEnabled,
    startRecording,
    stopRecording,
    clearRecording,
  }
}
