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
import { ProofStrip } from './ProofStrip'
import { Scorecard } from './Scorecard'
import type { PatchSearch } from './search'
import { SeasonStrip } from './SeasonStrip'
import { Legend, Stage } from './Stage'
import { useReveal } from './useReveal'

const ROUTE = '/patch/$patchId'
const DEFAULT_MODEL = 'lightgbm_oof'
const SPLIT: Record<PatchIndex['split'], string> = {
  test: '2026 test, held out, scored once',
  dev: '2025 dev',
  train: 'train',
  none: 'after the study',
}
const KINDS = { item: 'Items', rune: 'Runes', system: 'Systems' } as const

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

  return (
    <div ref={root}>
      <ProofStrip />

      <section className="grid items-end gap-x-10 gap-y-4 border-b border-line py-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <div>
          <div className="flex items-center gap-3">
            {step(neighbour(-1), 'Previous', '‹')}
            <span className="num text-[44px] leading-none" data-testid="patch-id">
              {index.id}
            </span>
            {step(neighbour(1), 'Next', '›')}
            <span className="label ml-2 text-ink">{SPLIT[index.split]}</span>
          </div>
          <p className="mt-2 mb-0 text-ink-2">
            Released {day(index.date)}, compared with {index.prev}. {index.games.toLocaleString()} pro games, {index.nChanged} of {index.nChampions} champions changed
            {index.riot.length > 1 ? `, notes of ${index.riot.join(' and ')}` : ''}.{' '}
            {index.url && (
              <a href={index.url} target="_blank" rel="noreferrer">
                Notes
              </a>
            )}
          </p>
        </div>
        <Scorecard index={index} model={model} derived={derived} />
      </section>

      <section className="border-b border-line py-3">
        <SeasonStrip patches={manifest.patches} current={index.id} model={model} search={search} />
      </section>

      <section className="py-5">
        <div className="mb-3 flex flex-wrap items-center gap-x-8 gap-y-3">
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

          {scored ? (
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                aria-pressed={!revealed}
                onClick={() => set({ state: 'forecast' })}
                className={`label border-0 bg-transparent p-0 text-[13px] ${revealed ? '' : 'text-ink'}`}
              >
                Patch day forecast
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
          ) : (
            <span className="label text-[13px] text-ink">Patch day forecast, no actuals yet</span>
          )}
        </div>

        <div className="mb-3 flex flex-wrap gap-x-1 gap-y-1" role="group" aria-label="Model">
          {stageModels.map((m) => {
            const covered = index.models.includes(m.id)
            return (
              <button
                key={m.id}
                type="button"
                disabled={!covered}
                aria-pressed={m.id === model.id}
                data-testid={`model-${m.id}`}
                title={covered ? m.inputs : `No forecast for ${index.id}`}
                onClick={() => selectModel(m.id)}
                className={`border px-2.5 py-1 ${m.id === model.id ? 'border-ink bg-ink text-bg' : covered ? 'border-line bg-transparent text-ink-2 hover:text-ink' : 'border-line bg-transparent text-muted line-through opacity-60'}`}
              >
                {m.label}
              </button>
            )
          })}
        </div>

        <p className="mt-0 mb-4 min-h-5 text-ink-2">
          <span className="text-ink">{model.label}:</span> {model.inputs}.{model.scale === 'rank' ? ' Order only, its numbers are not presence.' : ''}
          {wanted !== model.id && ` ${stageModels.find((m) => m.id === wanted)?.label ?? wanted} has no forecast for ${index.id}.`}
          {switched && (
            <span className="ml-3 text-ink" data-testid="switch-note">
              {switched.from} to {switched.to}:{' '}
              <span className="num text-base">
                {switched.changed} of {switched.total}
              </span>{' '}
              top-10 calls changed.
            </span>
          )}
        </p>

        <div className="mb-4">
          <Legend />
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
      </section>

      <ChampionTable patch={patch} derived={derived} model={model} revealed={revealed || !scored} onSelect={(name) => set({ champ: name })} />

      <details className="border-t border-line py-3">
        <summary className="label cursor-pointer text-ink">Item, rune and system changes ({patch.system.length})</summary>
        {(['item', 'rune', 'system'] as const).map((kind) => {
          const names = patch.system.filter((s) => s.kind === kind).map((s) => s.name)
          return names.length ? (
            <p key={kind} className="mt-2 mb-0 text-ink-2">
              <span className="label mr-2">{KINDS[kind]}</span>
              {names.join(', ')}
            </p>
          ) : null
        })}
      </details>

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
