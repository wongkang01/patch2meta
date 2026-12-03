import { useMemo, useRef } from 'react'
import { derive } from '../../data/derive'
import type { ChampionRow, ModelInfo, PatchFile, PatchIndex } from '../../data/types.gen'
import { pct, pp } from '../../lib/format'
import { gsap, reducedMotion, useGSAP } from '../../lib/motion'
import { ChampionIcon } from '../../ui/ChampionIcon'
import { IntentTag } from '../../ui/IntentTag'
import { RoleGlyph } from '../../ui/RoleGlyph'
import { VERDICTS, VerdictMark } from '../../ui/VerdictMark'
import { PresenceTrack } from './PresenceTrack'

interface Props {
  patch: PatchFile
  index: PatchIndex
  row: ChampionRow
  model: ModelInfo
  models: ModelInfo[]
  max: number
  revealed: boolean
  onClose: () => void
}

const DIRECTION = { '1': ['▲', 'var(--ink)', 'in the champion’s favour'], '-1': ['▼', 'var(--ink)', 'against the champion'], '0': ['·', 'var(--muted)', 'not a number'] } as const

/**
 * One champion on one patch: before, forecast and actual presence, every model's call, and the note lines
 * with Riot's rationale. Line arrows use LightGBM's own sign rule, so a shorter cooldown reads as a buff.
 */
export function Inspector({ patch, index, row, model, models, max, revealed, onClose }: Props) {
  const panel = useRef<HTMLElement>(null)
  useGSAP(
    () => {
      gsap.from(panel.current, reducedMotion() ? { autoAlpha: 0, duration: 0.1 } : { autoAlpha: 0, x: 24, duration: 0.22, ease: 'power2.out' })
    },
    { dependencies: [] },
  )
  const calls = useMemo(
    () => models.filter((m) => index.models.includes(m.id)).map((m) => ({ m, call: derive(patch, m.id).byName.get(row.name)! })),
    [patch, index, models, row.name],
  )
  const pred = row.pred[model.id] ?? null
  const actual = revealed ? row.actual : null
  return (
    <aside
      ref={panel}
      data-testid="inspector"
      aria-label={`${row.name} on patch ${patch.id}`}
      className="fixed inset-y-0 right-0 z-20 w-full max-w-[440px] overflow-y-auto border-l border-line bg-surface px-5 pt-4 pb-10"
    >
      <div className="flex items-start gap-3">
        <ChampionIcon name={row.name} size={56} />
        <div className="min-w-0 flex-1">
          <h2 className="m-0 font-display text-[28px] leading-none font-bold">{row.name}</h2>
          <div className="mt-1.5 flex items-center gap-2 text-ink-2">
            <RoleGlyph role={row.role} size={13} />
            {row.role ?? 'no role yet'}
            <IntentTag intent={row.intent} changed={row.changed} />
            {row.isNew && <span className="label text-[11px]">New, not scored</span>}
          </div>
        </div>
        <button type="button" onClick={onClose} aria-label="Close" className="border border-line bg-transparent px-2 py-1 text-ink-2 hover:text-ink">
          Esc
        </button>
      </div>

      <div className="mt-5">
        <PresenceTrack before={row.before} pred={pred} scale={model.scale} actual={actual} max={max} height={34} />
        <div className="mt-1 flex justify-between text-xs text-muted">
          <span>0%</span>
          <span>{pct(max, 0)} presence</span>
        </div>
        <dl className="mt-3 grid grid-cols-3 gap-3">
          <div>
            <dt className="label">Before</dt>
            <dd className="num m-0 text-2xl">{pct(row.before)}</dd>
          </div>
          <div>
            <dt className="label">Forecast</dt>
            <dd className="num m-0 text-2xl">
              {pred === null || pred === 0 ? 'no call' : model.scale === 'rank' ? (pred < 0 ? 'fall' : 'rise') : pct(Math.max(0, row.before + pred))}
            </dd>
            {pred !== null && pred !== 0 && model.scale === 'delta' && <dd className="m-0 text-xs text-muted">{pp(pred)} pp</dd>}
          </div>
          <div>
            <dt className="label">Actual</dt>
            <dd className="num m-0 text-2xl" data-testid="inspector-actual">
              {actual ? pct(actual.presence) : row.actual ? 'hidden' : 'pending'}
            </dd>
            {actual && (
              <dd className="m-0 text-xs text-muted">
                {pp(actual.delta)} pp, noise {'±'}
                {(actual.se * 100).toFixed(1)}
              </dd>
            )}
          </div>
        </dl>
      </div>

      <h3 className="label mt-6 mb-1 text-ink">Every model on {row.name}</h3>
      <table className="w-full border-collapse">
        <tbody>
          {calls.map(({ m, call }) => (
            <tr key={m.id} className="border-b border-line" style={{ color: m.id === model.id ? undefined : 'var(--ink-2)' }}>
              <td className={`py-1.5 pr-2 ${m.id === model.id ? 'font-semibold' : ''}`}>{m.label}</td>
              <td className="py-1.5 pr-2 text-right whitespace-nowrap">
                {call.pred === null || call.pred === 0 ? 'no call' : m.scale === 'rank' ? `${call.dir} #${call.rank}` : `${pp(call.pred)} pp`}
              </td>
              <td className="w-[150px] py-1.5 text-right">
                {revealed && row.actual && (
                  <span className="inline-flex items-center gap-1.5">
                    {VERDICTS[call.verdict].label} <VerdictMark verdict={call.verdict} size={14} />
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <h3 className="label mt-6 mb-1 text-ink">Patch notes</h3>
      {row.notes.length === 0 && (
        <p className="m-0 text-ink-2">No change to {row.name} in these notes. The call comes from pre-patch statistics, system changes and neighbours.</p>
      )}
      {row.notes.map((b) => (
        <section key={b.riot} className="border-b border-line py-3">
          <div className="flex items-center gap-2 text-xs text-muted">
            Patch {b.riot}
            {b.intent && <span>Riot's stated intent: {b.intent} (LLM-labelled)</span>}
          </div>
          {b.rationale && <p className="my-2 whitespace-pre-line text-ink-2">{b.rationale}</p>}
          <ul className="m-0 list-none p-0">
            {b.lines.map((l, i) => {
              const [glyph, color, title] = DIRECTION[`${l.direction}`]
              return (
                <li key={i} className="mb-1 flex gap-2 bg-mark px-2 py-1">
                  <span aria-label={title} title={title} className="w-3 shrink-0 text-center text-[10px] leading-5" style={{ color }}>
                    {glyph}
                  </span>
                  <span>{l.text}</span>
                </li>
              )
            })}
          </ul>
        </section>
      ))}
      {index.url && (
        <p className="mt-3 text-xs text-muted">
          <a href={index.url} target="_blank" rel="noreferrer">
            Official notes
          </a>
          . Note text and rationale: Riot Games.
        </p>
      )}
    </aside>
  )
}
