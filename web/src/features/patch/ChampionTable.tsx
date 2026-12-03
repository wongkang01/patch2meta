import { useMemo, useState } from 'react'
import type { Call, Derived } from '../../data/derive'
import type { ModelInfo, PatchFile } from '../../data/types.gen'
import { pct, pp } from '../../lib/format'
import { VERDICTS } from '../../ui/VerdictMark'

type Key = 'name' | 'role' | 'intent' | 'before' | 'pred' | 'actual' | 'verdict'
const COLUMNS: [Key, string, boolean][] = [
  ['name', 'Champion', false],
  ['role', 'Role', false],
  ['intent', 'Riot intent', false],
  ['before', 'Before', true],
  ['pred', 'Forecast', true],
  ['actual', 'Actual', true],
  ['verdict', 'Verdict', false],
]

const value = (c: Call, key: Key): string | number | null =>
  ({
    name: c.row.name,
    role: c.row.role,
    intent: c.row.changed ? (c.row.intent ?? 'unlabelled') : null,
    before: c.row.before,
    pred: c.pred,
    actual: c.row.actual?.delta ?? null,
    verdict: VERDICTS[c.verdict].label,
  })[key]

/** Every champion on the patch, sortable. Actual columns stay empty while the forecast state is shown. */
export function ChampionTable({ patch, derived, model, revealed, onSelect }: { patch: PatchFile; derived: Derived; model: ModelInfo; revealed: boolean; onSelect: (name: string) => void }) {
  const [sort, setSort] = useState<{ key: Key; desc: boolean }>({ key: 'pred', desc: false })
  const rows = useMemo(() => {
    const all = patch.champions.map((r) => derived.byName.get(r.name)!)
    return all.sort((a, b) => {
      const [x, y] = [value(a, sort.key), value(b, sort.key)]
      if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1
      const order = typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y))
      return sort.desc ? -order : order
    })
  }, [patch, derived, sort])
  return (
    <details className="border-t border-line py-3">
      <summary className="label cursor-pointer text-ink">All {patch.champions.length} champions</summary>
      <div className="mt-2 max-h-[70vh] overflow-auto">
        <table className="w-full border-collapse">
          <thead>
            <tr>
              {COLUMNS.map(([key, label, numeric]) => (
                <th
                  key={key}
                  aria-sort={sort.key === key ? (sort.desc ? 'descending' : 'ascending') : 'none'}
                  className={`label sticky top-0 bg-bg px-2 py-1.5 ${numeric ? 'text-right' : 'text-left'}`}
                >
                  <button type="button" className="label border-0 bg-transparent p-0" onClick={() => setSort((s) => ({ key, desc: s.key === key ? !s.desc : false }))}>
                    {label}
                    {sort.key === key ? (sort.desc ? ' ▼' : ' ▲') : ''}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.row.name} className="cursor-pointer border-t border-line hover:bg-raised" onClick={() => onSelect(c.row.name)}>
                <td className="px-2 py-1 font-semibold">{c.row.name}</td>
                <td className="px-2 py-1 text-ink-2">{c.row.role}</td>
                <td className="px-2 py-1 text-ink-2">{value(c, 'intent')}</td>
                <td className="px-2 py-1 text-right">{pct(c.row.before)}</td>
                <td className="px-2 py-1 text-right">
                  {c.pred === null || c.pred === 0 ? '' : model.scale === 'rank' ? `${c.dir} #${c.rank}` : pp(c.pred)}
                </td>
                <td className="px-2 py-1 text-right">{revealed ? pp(c.row.actual?.delta) : ''}</td>
                <td className="px-2 py-1 text-ink-2">{revealed || c.verdict === 'new' ? VERDICTS[c.verdict].label : ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}
