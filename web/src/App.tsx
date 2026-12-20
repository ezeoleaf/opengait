import { resolveWsUrl, useGaitStream } from './hooks/useGaitStream'
import { VideoSkeletonPanel } from './components/VideoSkeletonPanel'
import { MetricCards } from './components/MetricCards'
import { MetricHistoryCharts } from './components/MetricHistoryCharts'
import { RecordingScrubber } from './components/RecordingScrubber'
import { ExportReport } from './components/ExportReport'
import { ViewSelector } from './components/ViewSelector'
import { PreviewToggle } from './components/PreviewToggle'

export default function App() {
  const stream = useGaitStream({ url: resolveWsUrl() })

  return (
    <div className="mx-auto flex min-h-full max-w-[1440px] flex-col gap-5 px-4 py-5 md:px-6">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-4">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.28em] text-neon">Open Gait</p>
          <h1 className="font-display text-3xl font-extrabold tracking-tight text-ink md:text-4xl">
            Open Gait Dashboard
          </h1>
          <p className="mt-1 max-w-xl text-sm text-mute">
            Real-time running biomechanics — switch side, front, or back view for sagittal and
            frontal-plane form cues.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <ViewSelector
            value={stream.view}
            onChange={stream.setView}
            disabled={stream.status !== 'open'}
          />
          <PreviewToggle
            enabled={stream.previewEnabled}
            onChange={stream.setPreviewEnabled}
            disabled={stream.status !== 'open'}
          />
          <StatusPill status={stream.status} error={stream.error} />
          {stream.status !== 'open' ? (
            <button
              type="button"
              onClick={stream.connect}
              className="rounded-md border border-neon/50 bg-neon/10 px-3 py-2 font-mono text-xs uppercase tracking-wider text-neon hover:bg-neon/20"
            >
              Reconnect
            </button>
          ) : (
            <button
              type="button"
              onClick={stream.disconnect}
              className="rounded-md border border-line px-3 py-2 font-mono text-xs uppercase tracking-wider text-mute hover:text-ink"
            >
              Disconnect
            </button>
          )}
        </div>
      </header>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.7fr)_minmax(280px,0.7fr)]">
        <VideoSkeletonPanel
          metrics={stream.latest}
          frameDataUrl={stream.previewEnabled ? stream.frameDataUrl : null}
          live={stream.status === 'open'}
          previewEnabled={stream.previewEnabled}
          sourceWidth={stream.frameWidth}
          sourceHeight={stream.frameHeight}
          hint={
            stream.status === 'open' ? (
              'Connected — waiting for the first frame…'
            ) : (
              <span>
                Waiting for the open-gait backend at {stream.url}
                <br />
                Start it with <code className="text-neon">make demo</code> (or{' '}
                <code className="text-neon">cargo run --release -- --demo</code>) — this page
                reconnects automatically.
              </span>
            )
          }
        />
        <MetricCards
          metrics={stream.latest}
          cadenceHistory={stream.cadenceHistory}
          view={stream.view}
          fit={stream.fit}
        />
      </div>

      {stream.fitSummary ? (
        <section className="rounded-lg border border-line bg-panel/50 p-4 font-mono text-sm text-mute">
          <p className="text-[10px] uppercase tracking-[0.18em] text-neon">FIT compare summary</p>
          <p className="mt-1 text-ink">
            {stream.fitSummary.fit_path} · {stream.fitSummary.compared_frames} frames
            {stream.fitSummary.mean_abs_cadence_delta_spm != null
              ? ` · mean |Δ cadence| ${stream.fitSummary.mean_abs_cadence_delta_spm.toFixed(1)} SPM`
              : ''}
          </p>
        </section>
      ) : null}

      <MetricHistoryCharts
        history={stream.metricHistory}
        view={stream.view}
        calibrated={stream.cmPerPx != null}
      />

      <RecordingScrubber
        recording={stream.recording}
        recorded={stream.recorded}
        contactFrames={stream.contactFrames}
        onStart={stream.startRecording}
        onStop={stream.stopRecording}
        onClear={stream.clearRecording}
      />

      <ExportReport recorded={stream.recorded} contactFrames={stream.contactFrames} />

      <footer className="border-t border-line pt-3 pb-2 font-mono text-[11px] text-mute">
        open-gait · {stream.url}
        {stream.session
          ? ` · ${stream.session.source} · ${stream.session.modelLoaded ? stream.session.backend : 'synthetic pose'}`
          : ''}
        {stream.processingFps != null ? ` · ${stream.processingFps.toFixed(0)} fps` : ''} · view{' '}
        {stream.view} · facing {stream.facing ?? '—'}
        {stream.cmPerPx != null ? ` · ${stream.cmPerPx.toFixed(3)} cm/px` : ''}
        {stream.previewEnabled
          ? stream.frameDataUrl
            ? ' · live preview'
            : ' · preview on'
          : ' · video off'}
        {stream.latest?.roi ? ' · ROI' : ''}
      </footer>
    </div>
  )
}

function StatusPill({
  status,
  error,
}: {
  status: string
  error: string | null
}) {
  const color =
    status === 'open'
      ? 'text-signal border-signal/40 bg-signal/10'
      : status === 'connecting'
        ? 'text-caution border-caution/40 bg-caution/10'
        : 'text-risk border-risk/40 bg-risk/10'

  return (
    <div className={`rounded-md border px-3 py-2 font-mono text-[11px] uppercase tracking-wider ${color}`}>
      {status}
      {error ? <span className="ml-2 normal-case tracking-normal opacity-80">· {error}</span> : null}
    </div>
  )
}
