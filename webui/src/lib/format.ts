/** Dependency-free formatting and array/number helpers shared across chunks. */

const BYTE_UNITS = ["B", "KB", "MB", "GB", "TB"] as const

/** Formats a byte count (`0 B`, `317 MB`, `6.5 GB`). */
export function formatBytes(size: number, locale?: string): string {
  let value = Math.max(0, size)
  let unit = 0
  while (value >= 1024 && unit < BYTE_UNITS.length - 1) {
    value /= 1024
    unit++
  }
  const digits = unit === 0 || value >= 100 ? 0 : 1
  return `${locale !== undefined ? value.toLocaleString(locale, { maximumFractionDigits: digits }) : digits ? value.toFixed(1) : Math.round(value)} ${BYTE_UNITS[unit]}`
}

/** Formats a positive byte count, or returns `null` when missing/zero. */
export const formatOptionalBytes = (bytes: number | null | undefined, locale?: string): string | null =>
  bytes && bytes > 0 ? formatBytes(bytes, locale) : null

/** Formats an ISO date/time string as a localized medium date (`Mar 3, 2024`), falling back to raw input. */
export function formatDate(value: string | null | undefined, locale?: string): string {
  if (!value) return ""
  const d = new Date(value)
  return Number.isNaN(d.getTime()) ? value : d.toLocaleDateString(locale, { year: "numeric", month: "short", day: "numeric" })
}

/** Returns a shallow copy of `list` with the element at `from` moved to `to` (clamped). */
export function moveItem<T>(list: readonly T[], from: number, to: number): T[] {
  const next = [...list]
  if (from < 0 || from >= next.length) return next
  const [item] = next.splice(from, 1)
  next.splice(Math.max(0, Math.min(to, next.length)), 0, item as T)
  return next
}

/** Rounds a finite number to 4 decimal places. */
export const round4 = (value: number) => Math.round(value * 10_000) / 10_000
