/** Detail Daemon schedule math, daemon state extractor, and SVG curve path helper. */
export type ScheduleParams = {
  start: number; end: number; bias: number; amount: number; exponent: number; start_offset: number; end_offset: number; fade: number; smooth: boolean
}
export type DaemonState = ScheduleParams & { active: boolean; hires: boolean; mode: string }

export const SCHEDULE_DEFAULTS: ScheduleParams = {
  start: 0.2, end: 0.8, bias: 0.5, amount: 0.1, exponent: 1, start_offset: 0, end_offset: 0, fade: 0, smooth: true,
}

export const pyRound = (x: number): number => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x))

export function linspace(start: number, stop: number, num: number): number[] {
  if (num <= 0) return []
  if (num === 1) return [start]
  const step = (stop - start) / (num - 1)
  const out = Array.from({ length: num }, (_, i) => i * step + start)
  out[num - 1] = stop
  return out
}

function shape(values: number[], smooth: boolean, exponent: number, amount: number, offset: number): number[] {
  const out = values.map((v) => (smooth ? 0.5 * (1 - Math.cos(v * Math.PI)) : v) ** exponent)
  return out.some((v) => v !== 0) ? out.map((v) => v * (amount - offset) + offset) : out
}

export function makeSchedule(steps: number, p: ScheduleParams): number[] {
  const start = Math.min(p.start, p.end)
  const mid = start + p.bias * (p.end - start)
  const multipliers = new Array<number>(steps).fill(0)
  const clamp = (i: number) => Math.min(Math.max(i, 0), steps)
  const [startIdx, midIdx, endIdx] = [start, mid, p.end].map((x) => pyRound(x * (steps - 1))) as [number, number, number]
  const startValues = shape(linspace(0, 1, midIdx - startIdx + 1), p.smooth, p.exponent, p.amount, p.start_offset)
  const endValues = shape(linspace(1, 0, endIdx - midIdx + 1), p.smooth, p.exponent, p.amount, p.end_offset)
  for (let i = clamp(startIdx); i < clamp(midIdx + 1); i++) multipliers[i] = startValues[i - startIdx]!
  for (let i = clamp(midIdx); i < clamp(endIdx + 1); i++) multipliers[i] = endValues[i - midIdx]!
  for (let i = 0; i < clamp(startIdx); i++) multipliers[i] = p.start_offset
  for (let i = clamp(endIdx + 1); i < steps; i++) multipliers[i] = p.end_offset
  return multipliers.map((v) => v * (1 - p.fade))
}

export function summarize(values: readonly number[], p: ScheduleParams): { mean: number; peak: number; mid: number } {
  const mean = values.reduce((sum, v) => sum + v, 0) / Math.max(values.length, 1)
  const peak = Math.min(Math.max(Math.max(0, ...values.map(Math.abs)), -1), 1)
  const start = Math.min(p.start, p.end)
  return { mean, peak, mid: start + p.bias * (p.end - start) }
}

const NUMBER_KEYS = ["start", "end", "bias", "amount", "exponent", "start_offset", "end_offset", "fade"] as const

export function daemonState(values: Record<string, unknown> | undefined, prefix: string): DaemonState {
  const read = (name: string) => values?.[`${prefix}${name}`]
  const state: DaemonState = { ...SCHEDULE_DEFAULTS, active: read("active") === true, hires: read("hires") === true, mode: String(read("mode") ?? "both") }
  for (const key of NUMBER_KEYS) {
    const v = read(key)
    state[key] = typeof v === "number" && Number.isFinite(v) ? v : SCHEDULE_DEFAULTS[key]
  }
  state.smooth = read("smooth") === undefined ? SCHEDULE_DEFAULTS.smooth : read("smooth") === true
  return state
}

export function curvePath(values: readonly number[], width: number, height: number): string {
  const x = (i: number) => (values.length > 1 ? (i / (values.length - 1)) * width : 0)
  const y = (v: number) => ((1 - Math.min(Math.max(v, -1), 1)) / 2) * height
  return values.map((v, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(2)},${y(v).toFixed(2)}`).join(" ")
}
