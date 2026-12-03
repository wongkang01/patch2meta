import { useSuspenseQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { manifestQuery, summaryQuery } from '../../data/queries'
import { rho } from '../../lib/format'

const ROWS = ['lightgbm_oof', 'mean_reversion', 'llm_zeroshot', 'crowd']
const AXIS = 0.6

/** The claim and its evidence: season scores on the 2026 test patches against the three baselines. */
export function ProofStrip() {
  const { data: summary } = useSuspenseQuery(summaryQuery)
  const { data: manifest } = useSuspenseQuery(manifestQuery)
  const [subset, setSubset] = useState<'changed' | 'all'>('changed')
  const score = (model: string) => summary.scores.find((s) => s.model === model && s.split === 'test')
  const lead = summary.comparisons.find(
    (c) => c.a === 'lightgbm_oof' && c.b === 'mean_reversion' && c.subset === 'all' && c.split === 'test',
  )
  const x = (v: number) => `${(Math.min(AXIS, Math.max(0, v)) / AXIS) * 100}%`
  return (
    <section className="grid items-center gap-x-10 gap-y-4 border-b border-line py-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <div>
        <div className="label text-accent">Before a pro game is played</div>
        <h1 className="mt-1.5 mb-0 font-display text-[34px] leading-none font-bold tracking-tight">Pro draft shifts, called from the patch notes</h1>
        {lead && (
          <p className="mt-3 mb-0 text-ink-2">
            <span className="num text-lg text-ink">{rho(lead.meanDifference, true)}</span> over mean reversion{' '}
            <span className="text-muted">
              [{rho(lead.ci[0], true)}, {rho(lead.ci[1], true)}]
            </span>
            , ahead in {Math.round(lead.shareABetter * lead.nPatches)} of {lead.nPatches} patches
          </p>
        )}
      </div>
      <div>
        <div className="mb-2 flex items-baseline justify-between gap-4">
          <span className="label">Spearman, 2026 test</span>
          <span className="flex gap-3">
            {(['changed', 'all'] as const).map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={subset === s}
                onClick={() => setSubset(s)}
                className={`label border-0 border-b-2 bg-transparent px-0 pb-0.5 ${subset === s ? 'border-accent text-ink' : 'border-transparent'}`}
              >
                {s === 'changed' ? 'Changed' : 'All'}
              </button>
            ))}
          </span>
        </div>
        {ROWS.map((id, i) => {
          const stat = score(id)?.[subset === 'changed' ? 'rhoChanged' : 'rhoAll']
          if (!stat || stat.mean === null) return null
          return (
            <div key={id} className="grid grid-cols-[170px_1fr_48px] items-center gap-3 py-[3px]">
              <span className={i === 0 ? 'font-semibold' : 'text-ink-2'}>{manifest.models.find((m) => m.id === id)?.label}</span>
              <span className="relative h-4">
                <span className="absolute top-0 left-0 h-2.5" style={{ width: x(stat.mean), background: i === 0 ? 'var(--ink)' : 'var(--muted)' }} />
                {stat.ci && (
                  <span className="absolute bottom-0 h-0.5 bg-ink-2" style={{ left: x(stat.ci[0]), width: `calc(${x(stat.ci[1])} - ${x(stat.ci[0])})` }} />
                )}
              </span>
              <span className={`num text-right text-base ${i === 0 ? '' : 'text-ink-2'}`}>{rho(stat.mean)}</span>
            </div>
          )
        })}
        <p className="mt-1.5 mb-0 text-xs text-muted">{score('lightgbm_oof')?.rhoAll.nPatches} patches, scored once. Line: 95% interval.</p>
      </div>
    </section>
  )
}
