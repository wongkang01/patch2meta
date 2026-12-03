import { useSuspenseQuery } from '@tanstack/react-query'
import { Link, useNavigate, useParams, useSearch } from '@tanstack/react-router'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { callsChanged, derive } from '../../data/derive'
import { manifestQuery, patchQuery, summaryQuery } from '../../data/queries'
import type { PatchIndex } from '../../data/types.gen'
import { day } from '../../lib/format'
import { Flip, gsap, reducedMotion } from '../../lib/motion'
import { ChampionTable } from './ChampionTable'
import { Inspector } from './Inspector'
import { Tally } from './Tally'
import type { PatchSearch } from './search'
import { Legend, Stage } from './Stage'
import { useReveal } from './useReveal'

const ROUTE = '/patch/$patchId'
const DEFAULT_MODEL = 'lightgbm_oof'
const SPLIT: Record<PatchIndex['split'], string> = {
  test: 'held-out 2026 test',
  dev: '2025 dev',
  train: 'train',
  none: 'after the study',
}

const typing = (e: KeyboardEvent) => e.target instanceof HTMLElement && e.target.closest('input, textarea, select, [contenteditable]') !== null

export function PatchPage() {
  const { patchId } = useParams({ from: ROUTE })
  const search = useSearch({ from: ROUTE })
  const navigate = useNavigate({ from: ROUTE })
  const { data: manifest } = useSuspenseQuery(manifestQuery)
  const { data: summary } = useSuspenseQuery(summaryQuery)
  const { data: patch } = useSuspenseQuery(patchQuery(patchId))

  const at = manifest.patches.findIndex((p) => p.id === patchId)
  const index = manifest.patches[at]!
  const stageModels = manifest.models.filter((m) => m.stage)
  const wanted = search.model ?? DEFAULT_MODEL
  const model = stageModels.find((m) => m.id === (index.models.includes(wanted) ? wanted : index.models[0]))!
  const lens = search.lens ?? 'changed'
  const scored = index.status === 'scored'
  const revealed = scored && search.state !== 'forecast'
  const derived = useMemo(() => derive(patch, model.id), [patch, model.id])
  const max = useMemo(() => Math.max(0.3, Math.ceil(Math.max(...patch.champions.flatMap((r) => [r.before, r.actual?.presence ?? 0])) * 10) / 10), [patch])
  const selected = patch.champions.find((r) => r.name === search.champ)

  const set = (next: Partial<PatchSearch>) => navigate({ search: (prev) => ({ ...prev, ...next }), replace: true, resetScroll: false })
  const root = useRef<HTMLDivElement>(null)
  const reveal = useReveal(root, `${patchId}|${model.id}|${lens}`, scored, revealed)

  // Model switch: rows that stay glide to their new rank, and a line says how many top calls changed.
  const flip = useRef<Flip.FlipState | null>(null)
  const [switched, setSwitched] = useState<{ from: string; to: string; changed: number; total: number } | null>(null)
  const selectModel = (id: string) => {
    if (id === model.id || !root.current) return
    if (!reducedMotion()) flip.current = Flip.getState(root.current.querySelectorAll('[data-flip-id]'))
    const to = stageModels.find((m) => m.id === id)!
    setSwitched({ from: model.label, to: to.label, ...callsChanged(derived, derive(patch, id)) })
    set({ model: id })
  }
  useLayoutEffect(() => {
    const state = flip.current
    flip.current = null
    if (!state || !root.current) return
    Flip.from(state, {
      targets: root.current.querySelectorAll('[data-flip-id]'),
      duration: 0.5,
      ease: 'power2.inOut',
      stagger: 0.008,
      onEnter: (els) => gsap.fromTo(els, { opacity: 0 }, { opacity: 1, duration: 0.3, delay: 0.2 }),
    })
  }, [model.id])
  useEffect(() => setSwitched(null), [patchId])

  const neighbour = (step: number) => manifest.patches[at + step]?.id
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return
      const to = e.key === 'ArrowLeft' ? neighbour(-1) : e.key === 'ArrowRight' ? neighbour(1) : undefined
      if (to) navigate({ to: ROUTE, params: { patchId: to }, search: (prev) => ({ ...prev, champ: undefined }) })
      else if (e.key === 'Escape' && search.champ) set({ champ: undefined })
      else if (e.key === ' ' && scored && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault()
        set({ state: revealed ? 'forecast' : undefined })
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const test = (id: string) => summary.scores.find((s) => s.model === id && s.split === 'test')
  const step = (to: string | undefined, label: string, glyph: string) =>
    to ? (
      <Link to={ROUTE} params={{ patchId: to }} search={{ ...search, champ: undefined }} aria-label={`${label} patch, ${to}`} className="border border-line px-2.5 py-1 text-ink-2 no-underline hover:text-ink">
        {glyph}
      </Link>
    ) : (
      <span className="border border-line px-2.5 py-1 text-line">{glyph}</span>
    )

  const select = 'border border-line bg-surface px-2 py-1 text-ink'
  return (
    <div ref={root}>
      <section className="flex flex-wrap items-end justify-between gap-x-10 gap-y-5 border-b border-line py-6">
        <div>
          <div className="label text-accent">Before a pro game is played</div>
          <h1 className="mt-1.5 mb-0 font-display text-[34px] leading-none font-bold tracking-tight">Pro draft shifts, called from the patch notes</h1>
        </div>
        <div>
          <div className="flex items-center gap-2">
            {step(neighbour(-1), 'Previous', '\u2039')}
            <select
              aria-label="Patch"
              data-testid="patch-id"
              value={index.id}
              onChange={(e) => navigate({ to: ROUTE, params: { patchId: e.currentTarget.value }, search: (prev) => ({ ...prev, champ: undefined }) })}
              className="num cursor-pointer appearance-none border-0 bg-transparent px-1 text-center text-[40px] leading-none text-ink"
            >
              {[...manifest.patches].reverse().map((p) => (
                <option key={p.id} value={p.id}>
                  {p.id}
                </option>
              ))}
            </select>
            {step(neighbour(1), 'Next', '\u203A')}
          </div>
          <p className="mt-2 mb-0 text-xs text-muted">
            {day(index.date)} {'\u00B7'} {index.games.toLocaleString()} pro games {'\u00B7'} {SPLIT[index.split]}
            {index.url && (
              <>
                {' \u00B7 '}
                <a href={index.url} target="_blank" rel="noreferrer">
                  Notes
                </a>
              </>
            )}
          </p>
        </div>
      </section>

      <section className="py-5">
        <div className="mb-4 flex flex-wrap items-center gap-x-8 gap-y-3">
          <div className="flex gap-4" role="tablist" aria-label="Lens">
            {(
              [
                ['changed', `Changed by the patch (${index.nChanged})`],
                ['pool', 'Whole pool, top 10'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={lens === id}
                onClick={() => set({ lens: id === 'pool' ? 'pool' : undefined })}
                className={`label border-0 border-b-2 bg-transparent px-0 pb-1 text-[13px] ${lens === id ? 'border-accent text-ink' : 'border-transparent'}`}
              >
                {label}
              </button>
            ))}
          </div>

          {scored && (
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                aria-pressed={!revealed}
                onClick={() => set({ state: 'forecast' })}
                className={`label border-0 bg-transparent p-0 text-[13px] ${revealed ? '' : 'text-ink'}`}
              >
                Forecast
              </button>
              <input
                ref={reveal.slider}
                type="range"
                className="scrub w-36"
                min={0}
                max={1}
                step={0.001}
                defaultValue={revealed ? 1 : 0}
                aria-label="Scrub from forecast to pro reality"
                data-testid="reveal-slider"
                onInput={(e) => reveal.scrub(e.currentTarget.valueAsNumber)}
                onChange={(e) => {
                  const toReality = e.currentTarget.valueAsNumber >= 0.5
                  reveal.settle(toReality)
                  set({ state: toReality ? undefined : 'forecast' })
                }}
              />
              <button
                type="button"
                aria-pressed={revealed}
                data-testid="reveal"
                onClick={() => set({ state: undefined })}
                className={`label border-0 bg-transparent p-0 text-[13px] ${revealed ? 'text-ink' : ''}`}
              >
                Pro reality
              </button>
            </div>
          )}

          <label className="ml-auto flex items-center gap-2">
            <span className="label">Forecast by</span>
            <select data-testid="model-select" value={model.id} onChange={(e) => selectModel(e.currentTarget.value)} className={select}>
              {stageModels.map((m) => (
                <option key={m.id} value={m.id} disabled={!index.models.includes(m.id)}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="mb-4 flex min-h-7 flex-wrap items-center justify-between gap-x-8 gap-y-2">
          <Tally index={index} derived={derived} />
          <p className="m-0 text-ink-2">
            {wanted !== model.id && `${stageModels.find((m) => m.id === wanted)?.label ?? wanted} has no forecast for ${index.id}. `}
            {switched && (
              <span data-testid="switch-note">
                {switched.from} to {switched.to}:{' '}
                <span className="num text-base text-ink">
                  {switched.changed} of {switched.total}
                </span>{' '}
                top-10 calls changed
              </span>
            )}
          </p>
        </div>

        <Stage
          index={index}
          derived={derived}
          model={model}
          lens={lens}
          max={max}
          selected={selected?.name}
          onSelect={(name) => set({ champ: name === search.champ ? undefined : name })}
          season={{ fall: test(model.id)?.top10Fall.mean ?? null, rise: test(model.id)?.top10Rise.mean ?? null }}
        />

        {scored && (
          <div className="mt-5">
            <Legend />
          </div>
        )}
      </section>

      <ChampionTable patch={patch} derived={derived} model={model} revealed={revealed || !scored} onSelect={(name) => set({ champ: name })} />

      {selected && (
        <Inspector
          key={selected.name}
          patch={patch}
          index={index}
          row={selected}
          model={model}
          models={stageModels}
          max={max}
          revealed={revealed}
          onClose={() => set({ champ: undefined })}
        />
      )}
    </div>
  )
}
