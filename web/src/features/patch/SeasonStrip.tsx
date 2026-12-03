import { Link } from '@tanstack/react-router'
import type { ModelInfo, PatchIndex } from '../../data/types.gen'
import { rho } from '../../lib/format'
import type { PatchSearch } from './search'

const H = 56
const LO = -0.2
const HI = 0.8
const y = (v: number) => ((HI - Math.min(HI, Math.max(LO, v))) / (HI - LO)) * H
const GROUPS = [
  ['dev', '2025 dev'],
  ['test', '2026 test, held out'],
] as const

/**
 * Every scored patch as one bar: the selected model's Spearman over all champions, with mean reversion as
 * a tick. Bad patches stay in view; a bar below zero is amber.
 */
export function SeasonStrip({ patches, current, model, search }: { patches: PatchIndex[]; current: string; model: ModelInfo; search: PatchSearch }) {
  return (
    <nav aria-label="Scored patches" className="flex items-end gap-5 overflow-x-auto pb-1">
      {GROUPS.map(([split, label]) => (
        <div key={split}>
          <div className="relative flex items-stretch gap-[3px]" style={{ height: H }}>
            <div className="absolute inset-x-0 h-px bg-line" style={{ top: y(0) }} />
            {patches
              .filter((p) => p.split === split && p.status === 'scored')
              .map((p) => {
                const v = p.metrics[model.id]?.rhoAll ?? null
                const ref = p.metrics.mean_reversion?.rhoAll ?? null
                const tip = `${p.id}: ${model.label} ${rho(v)}` + (ref === null ? '' : `, mean reversion ${rho(ref)}`)
                return (
                  <Link
                    key={p.id}
                    to="/patch/$patchId"
                    params={{ patchId: p.id }}
                    search={{ ...search, champ: undefined }}
                    title={tip}
                    aria-label={tip}
                    aria-current={p.id === current ? 'page' : undefined}
                    className="relative block w-3.5 hover:bg-raised"
                    style={{ background: p.id === current ? 'var(--raised)' : undefined }}
                  >
                    {v !== null && (
                      <span
                        className="absolute inset-x-0"
                        style={{
                          top: Math.min(y(v), y(0)),
                          height: Math.max(1, Math.abs(y(v) - y(0))),
                          background: v < 0 ? 'var(--error)' : p.id === current ? 'var(--ink)' : 'var(--muted)',
                        }}
                      />
                    )}
                    {ref !== null && model.id !== 'mean_reversion' && <span className="absolute inset-x-0 h-0.5 bg-ink-2" style={{ top: y(ref) - 1 }} />}
                  </Link>
                )
              })}
          </div>
          <div className="label mt-1 text-[11px] text-muted">{label}</div>
        </div>
      ))}
      <p className="mb-5 max-w-[260px] text-xs text-muted">
        Spearman per patch for {model.label}. Tick: mean reversion. Amber: below zero.
      </p>
    </nav>
  )
}
