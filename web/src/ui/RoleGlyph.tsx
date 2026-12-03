import type { ReactNode } from 'react'

// Own drawings on a 16 px grid: lane position for top, mid and bot, blades for jungle, a shield for support.
const GLYPHS: Record<string, ReactNode> = {
  top: (
    <>
      <path d="M2 2h12l-3 3H5v6l-3 3z" fill="currentColor" />
      <path d="M14 6v8H6" fill="none" stroke="currentColor" strokeOpacity=".4" strokeWidth="1.5" />
    </>
  ),
  jungle: (
    <path
      d="M8 14C8 10 6.5 6 3.5 2.5 5 6 5.5 8 5.5 10 4.5 8.500 3.5 7.500 2.500 7 3 10 5 12.500 8 14zM8 14c0-4 1.500-8 4.500-11.500C11 6 10.500 8 10.500 10c1-1.500 2-2.500 3-3-.5 3-2.500 5.500-5.500 7z"
      fill="currentColor"
    />
  ),
  mid: (
    <>
      <path d="M11 2h3v3L5 14H2v-3z" fill="currentColor" />
      <path d="M2 7V2h5M14 9v5H9" fill="none" stroke="currentColor" strokeOpacity=".4" strokeWidth="1.5" />
    </>
  ),
  bot: (
    <>
      <path d="M14 14H2l3-3h6V5l3-3z" fill="currentColor" />
      <path d="M2 10V2h8" fill="none" stroke="currentColor" strokeOpacity=".4" strokeWidth="1.5" />
    </>
  ),
  support: <path d="M8 2l5 2v4c0 3-2 5-5 6-3-1-5-3-5-6V4zm0 3L6 6v2.500L8 11l2-2.500V6z" fill="currentColor" fillRule="evenodd" />,
}

export function RoleGlyph({ role, size = 12 }: { role: string | null; size?: number }) {
  const glyph = role ? GLYPHS[role] : undefined
  if (!glyph) return null
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" role="img" aria-label={role ?? undefined} className="shrink-0 text-muted">
      <title>{role}</title>
      {glyph}
    </svg>
  )
}
