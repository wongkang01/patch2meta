import type { Verdict } from '../data/derive'

export const VERDICTS: Record<Verdict, { label: string; color: string }> = {
  top10: { label: 'Top-10 hit', color: 'var(--hit)' },
  direction: { label: 'Right direction', color: 'var(--hit)' },
  noise: { label: 'Within noise', color: 'var(--muted)' },
  wrong: { label: 'Wrong way', color: 'var(--error)' },
  nocall: { label: 'No call', color: 'var(--muted)' },
  new: { label: 'New champion, not scored', color: 'var(--muted)' },
  pending: { label: 'Awaiting pro games', color: 'var(--muted)' },
}

export function VerdictMark({ verdict, size = 16 }: { verdict: Verdict; size?: number }) {
  const { label, color } = VERDICTS[verdict]
  const stroke = { fill: 'none', stroke: color, strokeWidth: 2, strokeLinecap: 'square' } as const
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" role="img" aria-label={label} className="shrink-0">
      <title>{label}</title>
      {verdict === 'top10' && (
        <>
          <rect width="16" height="16" rx="2" fill={color} />
          <path d="M4 8.500l2.500 2.500L12 5.500" fill="none" stroke="var(--bg)" strokeWidth="2.200" strokeLinecap="square" />
        </>
      )}
      {verdict === 'direction' && <path d="M3.500 8.500l3 3L12.500 5" {...stroke} />}
      {verdict === 'noise' && <path d="M3 6.500c2-2 3 0 5 0s3-2 5 0M3 10.500c2-2 3 0 5 0s3-2 5 0" {...stroke} strokeWidth={1.6} />}
      {verdict === 'wrong' && <path d="M4 4l8 8M12 4l-8 8" {...stroke} />}
      {(verdict === 'nocall' || verdict === 'pending') && <path d="M5 8h6" {...stroke} strokeWidth={1.6} />}
      {verdict === 'new' && <circle cx="8" cy="8" r="3" {...stroke} strokeWidth={1.6} />}
    </svg>
  )
}
