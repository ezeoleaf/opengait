import type { MetricStatus } from '../types/gait'

/** Threshold bands for live status badges. */
export function cadenceStatus(spm: number | null | undefined): MetricStatus {
  if (spm == null) return 'idle'
  if (spm >= 170 && spm <= 190) return 'optimal'
  if (spm >= 160 && spm < 170) return 'caution'
  if (spm > 190 && spm <= 200) return 'caution'
  return 'risk'
}

/** Signed ratio: foot landing under / behind the hip (≤ 0) is optimal. */
export function overstrideStatus(ratio: number | null | undefined): MetricStatus {
  if (ratio == null) return 'idle'
  if (ratio < 0.08) return 'optimal'
  if (ratio < 0.15) return 'caution'
  return 'risk'
}

/** Knee flexion from straight at initial contact (0° = fully extended). */
export function kneeFlexionStatus(flexion: number | null | undefined): MetricStatus {
  if (flexion == null) return 'idle'
  if (flexion >= 12 && flexion <= 25) return 'optimal'
  if (flexion >= 8 && flexion < 12) return 'caution'
  if (flexion > 25 && flexion <= 35) return 'caution'
  return 'risk'
}

export function torsoLeanStatus(deg: number | null | undefined): MetricStatus {
  if (deg == null) return 'idle'
  const abs = Math.abs(deg)
  if (abs >= 4 && abs <= 12) return 'optimal'
  if (abs < 4 || (abs > 12 && abs <= 18)) return 'caution'
  return 'risk'
}

/** Frontal pelvic obliquity — |deg| under ~5° is typical. */
export function hipDropStatus(deg: number | null | undefined): MetricStatus {
  if (deg == null) return 'idle'
  const abs = Math.abs(deg)
  if (abs <= 5) return 'optimal'
  if (abs <= 8) return 'caution'
  return 'risk'
}

export function lateralLeanStatus(deg: number | null | undefined): MetricStatus {
  if (deg == null) return 'idle'
  const abs = Math.abs(deg)
  if (abs <= 4) return 'optimal'
  if (abs <= 8) return 'caution'
  return 'risk'
}

export function kneeValgusStatus(deg: number | null | undefined): MetricStatus {
  if (deg == null) return 'idle'
  const abs = Math.abs(deg)
  if (abs <= 5) return 'optimal'
  if (abs <= 10) return 'caution'
  return 'risk'
}

/** Positive = ankle crossed the pelvic midline. Bands in cm (px fallback assumes ~720p). */
export function crossoverStatus(
  crossover: { value: number; unit: 'cm' | 'px' } | null | undefined,
): MetricStatus {
  if (crossover == null) return 'idle'
  const caution = crossover.unit === 'cm' ? 3 : 15
  if (crossover.value <= 0) return 'optimal'
  if (crossover.value <= caution) return 'caution'
  return 'risk'
}

export const STATUS_LABEL: Record<MetricStatus, string> = {
  optimal: 'Optimal',
  caution: 'Caution',
  risk: 'High Risk',
  idle: 'Waiting',
}

export const STATUS_CLASS: Record<MetricStatus, string> = {
  optimal: 'bg-signal/15 text-signal border-signal/40',
  caution: 'bg-caution/15 text-caution border-caution/40',
  risk: 'bg-risk/15 text-risk border-risk/40',
  idle: 'bg-line/40 text-mute border-line',
}
