import type { ReactNode } from 'react'
import type { Derived } from '../../data/derive'
import type { ModelInfo, PatchIndex } from '../../data/types.gen'
import { rho } from '../../lib/format'

function Cell({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="label flex min-h-8 items-end pb-0.5 leading-tight">{label}</div>
      <div className="num text-[26px] leading-tight">{value}</div>
      {note && <div className="text-xs text-muted">{note}</div>}
    </div>
  )
}

const hits = (calls: Derived['fallers']) => calls.filter((c) => c.verdict === 'top10').length

/**
 * How the selected model did on this patch. Spearman comes from the export (patch2meta.eval.metrics);
 * the hit counts are the verdicts of the rows on screen. Hidden until the reveal reaches it.
 */
export function Scorecard({ index, model, derived }: { index: PatchIndex; model: ModelInfo; derived: Derived }) {
  const m = index.metrics[model.id]
  const base = index.metrics.mean_reversion
  const versus = (v: number | null | undefined) => (model.id === 'mean_reversion' || v == null ? undefined : `mean reversion ${rho(v)}`)
  if (!m)
    return (
      <p className="text-ink-2" data-testid="forecast-note">
        Forecast only. {index.games.toLocaleString()} pro games have been played on {index.id}, and they are not scored in this build.
      </p>
    )
  return (
    <div data-rv="late" data-testid="scorecard" className="grid grid-cols-3 gap-x-5 gap-y-3 sm:grid-cols-6">
      <Cell label="Spearman, changed" value={<span data-testid="rho-changed">{rho(m.rhoChanged)}</span>} note={versus(base?.rhoChanged)} />
      <Cell label="Spearman, all" value={<span data-testid="rho-all">{rho(m.rhoAll)}</span>} note={versus(base?.rhoAll)} />
      <Cell label="Spearman, unchanged" value={rho(m.rhoUnchanged)} note={versus(base?.rhoUnchanged)} />
      <Cell label="Changed, right direction" value={`${derived.changedRight}/${derived.changedScored}`} note="of champions the patch touched" />
      <Cell label="Top-10 fallers hit" value={`${hits(derived.fallers)}/${derived.fallers.length}`} note="in the actual top 10" />
      <Cell label="Top-10 risers hit" value={`${hits(derived.risers)}/${derived.risers.length}`} note="in the actual top 10" />
    </div>
  )
}
