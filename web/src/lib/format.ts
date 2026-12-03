const MINUS = '−'

/** A change in presence in percentage points: 0.134 -> "+13.4". */
export function pp(x: number | null | undefined, digits = 1): string {
  if (x == null) return ''
  const v = Math.abs(x * 100).toFixed(digits)
  return (x > 0 ? '+' : x < 0 ? MINUS : '') + v
}

/** Presence as a share of games: 0.656 -> "65.6%". */
export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`

/** A correlation or a difference of correlations, signed when asked. */
export function rho(x: number | null | undefined, signed = false, digits = 3): string {
  if (x == null) return 'n/a'
  const v = Math.abs(x).toFixed(digits)
  return (x < 0 ? MINUS : signed ? '+' : '') + v
}

export const day = (iso: string) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
