import type { GaitMetrics, MetricHistoryPoint } from '../types/gait'

/** The side with the larger |valgus| (signed), or whichever side is present. */
export function pickValgus(m: GaitMetrics | null | undefined): number | null {
  const l = m?.left_knee_valgus_deg ?? null
  const r = m?.right_knee_valgus_deg ?? null
  if (l != null && r != null) return Math.abs(l) > Math.abs(r) ? l : r
  return l ?? r
}

/** Worst (largest) crossover across both feet, in cm when calibrated. */
export function pickCrossover(
  m: GaitMetrics | null | undefined,
): { value: number; unit: 'cm' | 'px' } | null {
  const cm = [m?.left_crossover_cm, m?.right_crossover_cm].filter((v): v is number => v != null)
  if (cm.length) return { value: Math.max(...cm), unit: 'cm' }
  const px = [m?.left_crossover_px, m?.right_crossover_px].filter((v): v is number => v != null)
  if (px.length) return { value: Math.max(...px), unit: 'px' }
  return null
}

/** Build a chart history point from one metrics sample. */
export function metricHistoryFromGait(m: GaitMetrics): MetricHistoryPoint {
  const contact = m.contact_stats
  const crossover = pickCrossover(m)
  return {
    t: m.timestamp_secs,
    knee: contact?.knee_flexion_deg ?? null,
    lean: m.torso_lean_deg,
    overstride: contact?.overstride_cm ?? contact?.overstride_px ?? null,
    hipDrop: m.hip_drop_deg ?? null,
    lateralLean: m.trunk_lateral_lean_deg ?? null,
    valgus: pickValgus(m),
    crossover: crossover?.value ?? null,
  }
}

export function toDataUrl(frame: string): string {
  return frame.startsWith('data:') ? frame : `data:image/jpeg;base64,${frame}`
}
