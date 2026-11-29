/** Greatest common divisor of rounded non-negative dimensions (at least 1). */
export function gcd(a: number, b: number): number {
  let x = Math.abs(Math.round(a))
  let y = Math.abs(Math.round(b))
  while (y !== 0) {
    const t = x % y
    x = y
    y = t
  }
  return x || 1
}

/** Reduced integer `[rw, rh]` ratio of positive dimensions `width` and `height`. */
export function reducedRatio(width: number, height: number): [number, number] {
  const d = gcd(width, height)
  return [Math.round(width / d), Math.round(height / d)]
}
