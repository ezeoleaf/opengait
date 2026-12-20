import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { CameraView, MetricHistoryPoint } from '../types/gait'

interface MetricHistoryChartsProps {
  history: MetricHistoryPoint[]
  view: CameraView
  /** Height calibration active → overstride / crossover series are in cm. */
  calibrated: boolean
}

function ChartCard({
  title,
  color,
  dataKey,
  unit,
  data,
}: {
  title: string
  color: string
  dataKey: keyof MetricHistoryPoint
  unit: string
  data: MetricHistoryPoint[]
}) {
  const series = data.filter((d) => d[dataKey] != null)
  const latest = series.length ? (series[series.length - 1][dataKey] as number) : null

  return (
    <div className="rounded-lg border border-line bg-panel/70 p-3">
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-mute">{title}</p>
        <p className="font-mono text-sm text-ink">
          {latest != null ? latest.toFixed(1) : '—'}
          <span className="ml-1 text-mute">{unit}</span>
        </p>
      </div>
      <div className="h-24">
        {series.length > 1 ? (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={series}>
              <XAxis dataKey="t" hide />
              <YAxis domain={['auto', 'auto']} hide />
              <Tooltip
                contentStyle={{
                  background: '#1e293b',
                  border: '1px solid #334155',
                  fontSize: 11,
                  fontFamily: 'IBM Plex Mono, monospace',
                }}
                labelFormatter={(t) => `t=${Number(t).toFixed(2)}s`}
                formatter={(value) => [
                  `${typeof value === 'number' ? value.toFixed(1) : value}${unit}`,
                  title,
                ]}
              />
              <Area
                type="monotone"
                dataKey={dataKey}
                stroke={color}
                fill={`${color}33`}
                strokeWidth={1.5}
                isAnimationActive={false}
                dot={false}
                connectNulls
              />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <p className="flex h-full items-center font-mono text-xs text-mute">Collecting samples…</p>
        )}
      </div>
    </div>
  )
}

export function MetricHistoryCharts({ history, view, calibrated }: MetricHistoryChartsProps) {
  const frontal = view === 'front' || view === 'back'
  const lengthUnit = calibrated ? 'cm' : 'px'

  return (
    <section className="rounded-lg border border-line bg-panel/50 p-4">
      <div className="mb-3">
        <h2 className="font-display text-lg font-semibold tracking-tight">Session trends</h2>
        <p className="text-sm text-mute">
          {frontal
            ? 'Rolling hip drop, lateral lean, valgus, and crossover over the live stream.'
            : 'Knee flexion at contact, torso lean, and overstride (contact averages) over the live stream.'}
        </p>
      </div>
      {frontal ? (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          <ChartCard title="Hip drop" color="#a78bfa" dataKey="hipDrop" unit="°" data={history} />
          <ChartCard
            title="Lateral lean"
            color="#fbbf24"
            dataKey="lateralLean"
            unit="°"
            data={history}
          />
          <ChartCard title="Knee valgus" color="#f87171" dataKey="valgus" unit="°" data={history} />
          <ChartCard
            title="Crossover"
            color="#22d3ee"
            dataKey="crossover"
            unit={lengthUnit}
            data={history}
          />
        </div>
      ) : (
        <div className="grid gap-3 md:grid-cols-3">
          <ChartCard
            title="Knee flexion @ IC"
            color="#4ade80"
            dataKey="knee"
            unit="°"
            data={history}
          />
          <ChartCard title="Torso lean" color="#fbbf24" dataKey="lean" unit="°" data={history} />
          <ChartCard
            title="Overstride"
            color="#f87171"
            dataKey="overstride"
            unit={lengthUnit}
            data={history}
          />
        </div>
      )}
    </section>
  )
}
