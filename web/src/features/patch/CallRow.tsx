import type { ReactNode } from 'react'
import type { Call } from '../../data/derive'
import type { ModelInfo } from '../../data/types.gen'
import { pct, pp } from '../../lib/format'
import { ChampionIcon } from '../../ui/ChampionIcon'
import { IntentTag } from '../../ui/IntentTag'
import { RoleGlyph } from '../../ui/RoleGlyph'
import { VerdictMark } from '../../ui/VerdictMark'
import { PresenceTrack } from './PresenceTrack'

interface Props {
  call: Call
  rank: number
  model: ModelInfo
  max: number
  selected: boolean
  onSelect: (name: string) => void
  /** Keeps a row's identity across model switches so Flip can move it. */
  flipId: string
  /** Replaces the "role, intent, before" line under the name. */
  sub?: ReactNode
}

export function CallHead() {
  return (
    <div className="call-head label">
      <span>#</span>
      <span />
      <span>Champion</span>
      <span className="flex items-center gap-1.5 whitespace-nowrap">
        <span className="inline-block h-1.5 w-3 border border-ink-2" />
        Forecast
        <span className="ml-1 inline-block h-1.5 w-3 bg-ink-2" />
        Actual
      </span>
      <span className="text-right">Fcst</span>
      <span className="text-right">Actual</span>
      <span />
    </div>
  )
}

/** One champion call. Cells marked data-rv stay hidden until the reveal timeline reaches them. */
export function CallRow({ call, rank, model, max, selected, onSelect, flipId, sub }: Props) {
  const { row, pred, verdict } = call
  const delta = row.actual?.delta
  return (
    <button
      type="button"
      className="call"
      data-flip-id={flipId}
      data-row
      data-testid={`call-${row.name}`}
      aria-current={selected}
      onClick={() => onSelect(row.name)}
    >
      <span className="num text-[15px] text-muted">{rank}</span>
      <ChampionIcon name={row.name} />
      <span className="min-w-0">
        <span className="flex items-center gap-2">
          <span className="truncate font-semibold">{row.name}</span>
          <IntentTag intent={row.intent} changed={row.changed} />
        </span>
        <span className="flex items-center gap-1.5 text-xs text-muted">
          {sub ?? (
            <>
              <RoleGlyph role={row.role} />
              {pct(row.before)} before
            </>
          )}
        </span>
      </span>
      <PresenceTrack before={row.before} pred={pred} scale={model.scale} actual={row.actual} max={max} />
      <span className="text-right">
        {pred === null || pred === 0 ? (
          <span className="text-xs text-muted">no call</span>
        ) : model.scale === 'rank' ? (
          <span className="label">{pred < 0 ? 'Fall' : 'Rise'}</span>
        ) : (
          pp(pred)
        )}
      </span>
      <span data-rv="num" className="text-right font-semibold" style={{ color: delta == null ? undefined : delta < 0 ? 'var(--fall)' : 'var(--rise)' }}>
        {pp(delta)}
      </span>
      <span data-rv="verdict" className="flex justify-end">
        {row.actual || verdict === 'new' ? <VerdictMark verdict={verdict} /> : null}
      </span>
    </button>
  )
}
