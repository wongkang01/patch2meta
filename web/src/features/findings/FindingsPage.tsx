import { useSuspenseQuery } from '@tanstack/react-query'
import { Link, useSearch } from '@tanstack/react-router'
import { useState } from 'react'
import { manifestQuery, summaryQuery } from '../../data/queries'
import type { Comparison, ModelScore, Stat } from '../../data/types.gen'
import { rho } from '../../lib/format'
import { ForestPlot } from './ForestPlot'

type Split = Comparison['split']
type Pair = [label: string, a: string, b: string, subset: Comparison['subset'], split: Split]

interface Finding {
  id: string
  claim: string
  verdict: string
  /** hit: supported. error: not supported. muted: not answered. */
  tone: 'hit' | 'error' | 'muted'
  pairs: Pair[]
  threshold?: number
  note: string
}

// The proposal's hypotheses, each tied to the paired comparisons committed in data/results/.
const FINDINGS: Finding[] = [
  {
    id: 'RQ1',
    claim: 'Patch notes and pre-patch statistics forecast the draft shift better than mean reversion.',
    verdict: 'Supported',
    tone: 'hit',
    pairs: [
      ['LightGBM against mean reversion, all champions, test', 'lightgbm_oof', 'mean_reversion', 'all', 'test'],
      ['Same, unchanged champions, test', 'lightgbm_oof', 'mean_reversion', 'unchanged', 'test'],
    ],
    note: 'Against the zero-shot LLM and the Reddit crowd only the season scores in the table exist. No paired interval has been computed for them.',
  },
  {
    id: 'H1',
    claim: 'On changed champions the text model beats LightGBM by at least 0.10, and the gain comes from mechanic changes, reworks, and item, map and objective changes.',
    verdict: 'Rejected',
    tone: 'error',
    threshold: 0.1,
    pairs: [
      ['ModernBERT against LightGBM, changed, test', 'text_B_modernbert_ft', 'lightgbm_oof', 'changed', 'test'],
      ['Qwen3-8B QLoRA against LightGBM, changed, test', 'text_qlora_qwen3_8b', 'lightgbm_oof', 'changed', 'test'],
      ['ModernBERT against LightGBM, changed, dev', 'text_B_modernbert_ft', 'lightgbm_oof', 'changed', 'dev'],
      ['ModernBERT against LightGBM, all, test', 'text_B_modernbert_ft', 'lightgbm_oof', 'all', 'test'],
      ['Qwen3-8B QLoRA against LightGBM, all, test', 'text_qlora_qwen3_8b', 'lightgbm_oof', 'all', 'test'],
    ],
    note: 'Both text models learn a correction to LightGBM’s forecast from the prose. The correction stayed near zero, so their rankings are LightGBM’s. Switch models on any patch to see it: almost no top-10 call changes. The second clause is not testable, because there is no gain to split by change type.',
  },
  {
    id: 'H2',
    claim: 'On unchanged champions the graph stage beats no change, and text-similarity edges add to game-statistics edges.',
    verdict: 'Partly supported',
    tone: 'hit',
    pairs: [
      ['Graph only against no change, unchanged, test', 'graph_only', 'no_change', 'unchanged', 'test'],
      ['Same, dev', 'graph_only', 'no_change', 'unchanged', 'dev'],
      ['Text edges added to the graph, unchanged, test', 'graph_text', 'graph', 'unchanged', 'test'],
      ['LightGBM + graph against LightGBM, unchanged, test', 'graph', 'lightgbm_oof', 'unchanged', 'test'],
    ],
    note: 'The graph alone carries signal, text edges add nothing, and the stage does not improve on LightGBM, whose CV-selected configuration had already dropped the graph features. This stage was specified after the main test results were known and scored in a second, logged test read.',
  },
  {
    id: 'Audit',
    claim: 'An LLM scores higher on patches before its training cutoff than after it.',
    verdict: 'Not supported',
    tone: 'error',
    pairs: [],
    note: 'Neither Qwen3-32B (cutoff 2025-04-29; notes gap −0.027 [−0.115, +0.071], anon drop +0.005 [−0.080, +0.099]) nor Qwen3-235B (cutoff 2025-07-22; notes gap −0.003 [−0.126, +0.123], anon drop +0.033 [−0.093, +0.140]) forecasts better before its cutoff on train + dev patches. Both recall pre-cutoff patches better than later ones (by +0.082 and +0.113 relative to persistence), but their recall (0.13 and 0.27) stays far below the 0.89 from copying the previous patch, and that memory does not carry into forecasting.',
  },
]

const COLUMNS: [key: keyof ModelScore & `${'rho' | 'top10' | 'mae'}${string}`, label: string][] = [
  ['rhoAll', 'Spearman, all'],
  ['rhoChanged', 'Changed'],
  ['rhoUnchanged', 'Unchanged'],
  ['top10Rise', 'Risers@10'],
  ['top10Fall', 'Fallers@10'],
  ['mae', 'MAE, pp'],
]

function StatCell({ stat, scale = 1, digits = 3 }: { stat: Stat; scale?: number; digits?: number }) {
  if (stat.mean === null) return <td className="px-2 py-1.5 text-right text-muted">n/a</td>
  return (
    <td className="px-2 py-1.5 text-right whitespace-nowrap">
      <span className="font-semibold">{rho(stat.mean * scale, false, digits)}</span>
      {stat.ci && (
        <span className="ml-1.5 text-xs text-muted">
          [{rho(stat.ci[0] * scale, false, digits)}, {rho(stat.ci[1] * scale, false, digits)}]
        </span>
      )}
    </td>
  )
}

export function FindingsPage() {
  const { split = 'test' } = useSearch({ from: '/findings' })
  const { data: summary } = useSuspenseQuery(summaryQuery)
  const { data: manifest } = useSuspenseQuery(manifestQuery)
  const [sort, setSort] = useState<(typeof COLUMNS)[number][0]>('rhoAll')
  const info = (id: string) => manifest.models.find((m) => m.id === id)
  const scores = summary.scores
    .filter((s) => s.split === split)
    .sort((a, b) => (sort === 'mae' ? 1 : -1) * ((a[sort].mean ?? -1) - (b[sort].mean ?? -1)))
  const find = ([, a, b, subset, sp]: Pair) => summary.comparisons.find((c) => c.a === a && c.b === b && c.subset === subset && c.split === sp)
  const lgbm = (sp: Split) => summary.scores.find((s) => s.model === 'lightgbm_oof' && s.split === sp)
  const reversion = summary.scores.find((s) => s.model === 'mean_reversion' && s.split === 'test')

  return (
    <div className="py-6">
      <h1 className="m-0 font-display text-[30px] leading-tight font-bold">Findings</h1>
      <p className="mt-1 max-w-[70ch] text-ink-2">
        Mean within-patch Spearman between forecast and realised change in presence, with 95% intervals from resampling patches. The 2026 test patches were scored
        after the model freeze, in one logged run plus a second logged read for the graph stage.
      </p>

      <div className="mt-6 mb-2 flex items-baseline gap-5">
        <h2 className="label m-0 text-[13px] text-ink">Model arena</h2>
        {(['test', 'dev'] as const).map((s) => (
          <Link
            key={s}
            to="/findings"
            search={{ split: s === 'dev' ? 'dev' : undefined }}
            replace
            className={`label border-b-2 pb-0.5 no-underline ${split === s ? 'border-accent text-ink' : 'border-transparent'}`}
          >
            {s === 'test' ? '2026 test' : '2025 dev'}
          </Link>
        ))}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse" data-testid="arena">
          <thead>
            <tr className="border-b border-line">
              <th className="label px-2 py-1.5 text-left">Model</th>
              {COLUMNS.map(([key, label]) => (
                <th key={key} className="px-2 py-1.5 text-right" aria-sort={sort === key ? (key === 'mae' ? 'ascending' : 'descending') : 'none'}>
                  <button type="button" onClick={() => setSort(key)} className={`label border-0 bg-transparent p-0 ${sort === key ? 'text-ink' : ''}`}>
                    {label}
                    {sort === key ? (key === 'mae' ? ' ▲' : ' ▼') : ''}
                  </button>
                </th>
              ))}
              <th className="label px-2 py-1.5 text-right">Patches</th>
            </tr>
          </thead>
          <tbody>
            {scores.map((s) => (
              <tr key={s.model} className="border-b border-line">
                <td className="px-2 py-1.5">
                  <div className="font-semibold">{info(s.model)?.label ?? s.model}</div>
                  <div className="text-xs text-muted">{info(s.model)?.inputs}</div>
                </td>
                <StatCell stat={s.rhoAll} />
                <StatCell stat={s.rhoChanged} />
                <StatCell stat={s.rhoUnchanged} />
                <StatCell stat={s.top10Rise} digits={2} />
                <StatCell stat={s.top10Fall} digits={2} />
                {info(s.model)?.scale === 'rank' ? <td className="px-2 py-1.5 text-right text-muted">order only</td> : <StatCell stat={s.mae} scale={100} digits={2} />}
                <td className="px-2 py-1.5 text-right text-ink-2">
                  {s.rhoAll.nPatches}
                  {s.missingRows > 0 && <span className="text-xs text-muted"> ({s.missingRows} rows missing)</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {FINDINGS.map((f) => (
        <section key={f.id} className="mt-8 border-t border-line pt-4" data-testid={`finding-${f.id}`}>
          <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
            <span className="num text-xl text-muted">{f.id}</span>
            <h2 className="m-0 max-w-[75ch] text-base font-semibold">{f.claim}</h2>
            <span className="label text-[13px]" style={{ color: `var(--${f.tone})` }}>
              {f.verdict}
            </span>
          </div>
          {f.pairs.length > 0 && (
            <div className="mt-3">
              <ForestPlot rows={f.pairs.map((p) => ({ label: p[0], comparison: find(p) }))} threshold={f.threshold} />
            </div>
          )}
          <p className="mt-2 mb-0 max-w-[80ch] text-ink-2">{f.note}</p>
        </section>
      ))}

      <section className="mt-8 border-t border-line pt-4">
        <h2 className="label m-0 text-[13px] text-ink">Limits</h2>
        <ul className="mt-2 mb-0 max-w-[80ch] list-none p-0 text-ink-2 [&>li]:py-1">
          <li>
            Label noise caps Spearman near <span className="num text-base text-ink">{rho(summary.noiseCeilingDev.all, false, 2)}</span> on 2025 dev. LightGBM reaches{' '}
            <span className="num text-base text-ink">{rho(lgbm('dev')?.rhoAll.mean)}</span> there and{' '}
            <span className="num text-base text-ink">{rho(lgbm('test')?.rhoAll.mean)}</span> on test: most of the draft shift is still unexplained.
          </li>
          <li>
            Risers are harder than fallers: top-10 precision <span className="num text-base text-ink">{rho(lgbm('test')?.top10Rise.mean, false, 2)}</span> against{' '}
            <span className="num text-base text-ink">{rho(lgbm('test')?.top10Fall.mean, false, 2)}</span>. Mean reversion alone gets{' '}
            <span className="num text-base text-ink">{rho(reversion?.top10Fall.mean, false, 2)}</span> on fallers, so the model's edge is in ranking changed
            champions and in risers, not in spotting which popular picks drop.
          </li>
          <li>Forecast sizes are conservative: actual changes are typically about 2.6 times larger than the forecast. Read the order, not the size.</li>
        </ul>
      </section>
    </div>
  )
}
