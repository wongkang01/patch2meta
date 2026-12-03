import type { ReactNode } from 'react'
import type { Call, Derived, Verdict } from '../../data/derive'
import type { ModelInfo, PatchIndex } from '../../data/types.gen'
import { VERDICTS, VerdictMark } from '../../ui/VerdictMark'
import { CallHead, CallRow } from './CallRow'

interface Props {
  index: PatchIndex
  derived: Derived
  model: ModelInfo
  lens: 'changed' | 'pool'
  max: number
  selected: string | undefined
  onSelect: (name: string) => void
  /** Season mean of top-10 precision for this model on the 2026 test patches, when it has one. */
  season: { fall: number | null; rise: number | null }
}

function List({ title, note, calls, lane, ...row }: { title: string; note?: ReactNode; calls: Call[]; lane: string } & Pick<Props, 'model' | 'max' | 'selected' | 'onSelect'>) {
  return (
    <section className="min-w-0">
      <div className="mb-2 flex items-baseline justify-between gap-3">
        <h2 className="label m-0 text-ink">
          {title} <span className="text-muted">{calls.length}</span>
        </h2>
        {note && <span className="text-xs text-muted">{note}</span>}
      </div>
      <CallHead />
      {calls.map((c, i) => (
        <CallRow
          key={c.row.name}
          call={c}
          rank={i + 1}
          flipId={`${lane}:${c.row.name}`}
          selected={row.selected === c.row.name}
          model={row.model}
          max={row.max}
          onSelect={row.onSelect}
        />
      ))}
      {calls.length === 0 && <p className="px-2 py-3 text-muted">None.</p>}
    </section>
  )
}

const LEGEND: Verdict[] = ['top10', 'direction', 'noise', 'wrong']

export function Legend() {
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-ink-2">
      <span className="flex items-center gap-1.5">
        <span className="inline-block h-3 w-0.5 bg-ink" /> before
      </span>
      <span className="flex items-center gap-1.5">
        <span className="inline-block h-2 w-5 border-[1.5px] border-ink-2" /> forecast
      </span>
      <span className="flex items-center gap-1.5">
        <span className="inline-block h-2 w-5 bg-ink-2" /> actual
      </span>
      <span className="flex items-center gap-1.5">
        <span className="inline-block size-2" style={{ background: 'var(--fall)' }} /> fell
        <span className="ml-1 inline-block size-2" style={{ background: 'var(--rise)' }} /> rose
      </span>
      {LEGEND.map((v) => (
        <span key={v} className="flex items-center gap-1.5">
          <VerdictMark verdict={v} size={14} /> {VERDICTS[v].label}
        </span>
      ))}
    </div>
  )
}

const tenth = (v: number | null) => (v === null ? null : `2026 season: ${(v * 10).toFixed(1)} of 10 land in the actual top 10`)

/** The two call lists for the chosen lens and, on the pool lens, the movers the model missed. */
export function Stage({ index, derived, model, lens, max, selected, onSelect, season }: Props) {
  const row = { model, max, onSelect }
  const list = { ...row, selected }
  const scored = index.status === 'scored'
  return (
    <div>
      <div className="grid gap-x-10 gap-y-8 lg:grid-cols-2">
        {lens === 'changed' ? (
          <>
            <List title="Changed, forecast to fall" calls={derived.changedFall} lane="cf" {...list} />
            <List title="Changed, forecast to rise" calls={derived.changedRise} lane="cr" {...list} />
            {derived.changedNoCall.length > 0 && <List title="Changed, no call" calls={derived.changedNoCall} lane="cn" {...list} />}
          </>
        ) : (
          <>
            <List title="Forecast to fall, top" note={tenth(season.fall)} calls={derived.fallers} lane="pf" {...list} />
            <List title="Forecast to rise, top" note={tenth(season.rise)} calls={derived.risers} lane="pr" {...list} />
          </>
        )}
      </div>
      {lens === 'pool' && scored && (
        <section data-rv="late" data-testid="missed" className="mt-8">
          <h2 className="label m-0 mb-2 text-ink">
            Missed movers <span className="text-muted">{derived.missed.length}</span>
            <span className="ml-3 tracking-normal text-muted normal-case">in the actual top 10, not in the forecast top 10 for that direction</span>
          </h2>
          <div className="grid gap-x-10 lg:grid-cols-2">
            {(['fall', 'rise'] as const).map((dir) => (
              <div key={dir} className="min-w-0">
                {derived.missed
                  .filter((c) => c.actualTop?.dir === dir)
                  .map((c) => (
                    <CallRow
                      key={c.row.name}
                      call={c}
                      rank={c.actualTop!.rank}
                      flipId={`m${dir}:${c.row.name}`}
                      selected={selected === c.row.name}
                      sub={c.rank === null ? 'no call' : `forecast: ${c.dir} #${c.rank}`}
                      {...row}
                    />
                  ))}
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  )
}
