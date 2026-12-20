import { jsPDF } from 'jspdf'
import type { GaitMetrics, OverstrideSample, RecordedFrame } from '../types/gait'
import { pickCrossover, pickValgus } from './metrics'

export interface ContactSnapshot {
  index: number
  timestamp_secs: number
  side: 'left' | 'right'
  knee_flexion_deg: number | null
  overstride_ratio: number | null
  overstride_cm: number | null
  torso_lean_deg: number | null
}

export interface FrontalSummary {
  frames: number
  meanAbsHipDropDeg: number | null
  peakHipDropDeg: number | null
  peakValgusDeg: number | null
  peakCrossover: { value: number; unit: 'cm' | 'px' } | null
}

export interface SessionReport {
  generatedAt: string
  durationSecs: number
  frameCount: number
  contactCount: number
  averageCadenceSpm: number | null
  peakCadenceSpm: number | null
  averageTorsoLeanDeg: number | null
  averageKneeFlexionIcDeg: number | null
  averageOverstrideRatio: number | null
  averageOverstrideCm: number | null
  /** Present when part of the clip was recorded in front / back view. */
  frontal: FrontalSummary | null
  contactSnapshots: ContactSnapshot[]
}

const avg = (arr: number[]) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null)
const defined = <T,>(v: T | null | undefined): v is T => v != null
/** Value with the largest magnitude, keeping its sign. */
const peak = (arr: number[]) =>
  arr.length ? arr.reduce((best, v) => (Math.abs(v) > Math.abs(best) ? v : best)) : null

function contactSamples(m: GaitMetrics): Array<['left' | 'right', OverstrideSample | null]> {
  const out: Array<['left' | 'right', OverstrideSample | null]> = []
  if (m.left_foot_strike) out.push(['left', m.left_overstride])
  if (m.right_foot_strike) out.push(['right', m.right_overstride])
  return out
}

export function buildSessionReport(
  recorded: RecordedFrame[],
  contactFrames: number[],
): SessionReport {
  const metrics = recorded.map((f) => f.metrics)
  const cadences = metrics.map((m) => m.cadence_spm).filter(defined)
  const leans = metrics.map((m) => m.torso_lean_deg).filter(defined)

  const contactSnapshots: ContactSnapshot[] = contactFrames.flatMap((index) => {
    const m = recorded[index]?.metrics
    if (!m) return []
    return contactSamples(m).map(([side, o]) => ({
      index,
      timestamp_secs: m.timestamp_secs,
      side,
      knee_flexion_deg: o?.knee_flexion_deg ?? null,
      overstride_ratio: o?.overstride_ratio ?? null,
      overstride_cm: o?.ahead_cm ?? null,
      torso_lean_deg: m.torso_lean_deg,
    }))
  })

  const frontalFrames = metrics.filter((m) => m.view === 'front' || m.view === 'back')
  const hipDrops = frontalFrames.map((m) => m.hip_drop_deg).filter(defined)
  const crossovers = frontalFrames.map(pickCrossover).filter(defined)
  const crossUnit = crossovers.some((c) => c.unit === 'cm') ? 'cm' : 'px'
  const crossValues = crossovers.filter((c) => c.unit === crossUnit).map((c) => c.value)

  const t0 = metrics[0]?.timestamp_secs ?? 0
  const t1 = metrics[metrics.length - 1]?.timestamp_secs ?? 0

  return {
    generatedAt: new Date().toISOString(),
    durationSecs: Math.max(0, t1 - t0),
    frameCount: recorded.length,
    contactCount: contactSnapshots.length,
    averageCadenceSpm: avg(cadences),
    peakCadenceSpm: cadences.length ? Math.max(...cadences) : null,
    averageTorsoLeanDeg: avg(leans),
    averageKneeFlexionIcDeg: avg(contactSnapshots.map((c) => c.knee_flexion_deg).filter(defined)),
    averageOverstrideRatio: avg(contactSnapshots.map((c) => c.overstride_ratio).filter(defined)),
    averageOverstrideCm: avg(contactSnapshots.map((c) => c.overstride_cm).filter(defined)),
    frontal: frontalFrames.length
      ? {
          frames: frontalFrames.length,
          meanAbsHipDropDeg: avg(hipDrops.map(Math.abs)),
          peakHipDropDeg: peak(hipDrops),
          peakValgusDeg: peak(frontalFrames.map(pickValgus).filter(defined)),
          peakCrossover: crossValues.length
            ? { value: Math.max(...crossValues), unit: crossUnit }
            : null,
        }
      : null,
    contactSnapshots,
  }
}

export function downloadJsonReport(report: SessionReport, filename = 'open-gait-report.json') {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
  triggerDownload(blob, filename)
}

const fmt = (v: number | null | undefined, digits = 1, unit = '') =>
  v == null ? '—' : `${v.toFixed(digits)}${unit}`

export function downloadPdfReport(report: SessionReport, filename = 'open-gait-report.pdf') {
  const doc = new jsPDF()
  let y = 20
  const line = (text: string, size = 11) => {
    if (y > 275) {
      doc.addPage()
      y = 20
    }
    doc.setFontSize(size)
    doc.text(text, 14, y)
    y += size * 0.55 + 4
  }

  line('Open Gait Dashboard — Session Report', 18)
  line(`Generated ${report.generatedAt}`, 10)
  y += 4
  line(`Duration: ${report.durationSecs.toFixed(1)} s`)
  line(`Frames: ${report.frameCount}  ·  Foot contacts: ${report.contactCount}`)
  line(
    `Avg cadence: ${fmt(report.averageCadenceSpm, 0)} SPM  ·  Peak: ${fmt(report.peakCadenceSpm, 0)}`,
  )
  line(`Avg knee flexion @ IC: ${fmt(report.averageKneeFlexionIcDeg, 1, '°')}`)
  line(`Avg torso lean: ${fmt(report.averageTorsoLeanDeg, 1, '°')}`)
  line(
    `Avg overstride: ${fmt(report.averageOverstrideCm, 1, ' cm')}  ·  ratio ${fmt(report.averageOverstrideRatio, 3)}`,
  )
  if (report.frontal) {
    const f = report.frontal
    y += 4
    line('Frontal plane', 13)
    line(`Hip drop: mean |${fmt(f.meanAbsHipDropDeg, 1, '°')}|  ·  peak ${fmt(f.peakHipDropDeg, 1, '°')}`)
    line(`Peak knee valgus: ${fmt(f.peakValgusDeg, 1, '°')}`)
    line(
      `Peak crossover: ${f.peakCrossover ? fmt(f.peakCrossover.value, 1, ` ${f.peakCrossover.unit}`) : '—'}`,
    )
  }
  y += 6
  line('Ground-contact snapshots', 13)
  for (const snap of report.contactSnapshots.slice(0, 40)) {
    line(
      `#${snap.index}  t=${snap.timestamp_secs.toFixed(2)}s  ${snap.side.padEnd(5)}  knee ${fmt(snap.knee_flexion_deg, 1, '°')}  overstride ${fmt(snap.overstride_cm, 1, ' cm')} (ratio ${fmt(snap.overstride_ratio, 3)})`,
      9,
    )
  }
  doc.save(filename)
}

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}
