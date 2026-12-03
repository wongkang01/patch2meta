import type { ChampionRow, PatchFile } from './types.gen'

export type Dir = 'fall' | 'rise'
/**
 * How one call landed.
 *   top10      in the model's top 10 for a direction and in the actual top 10 for it (the paper's metric)
 *   direction  the sign is right
 *   noise      the actual change is no larger than its sampling standard error, so neither right nor wrong
 *   wrong      the sign is wrong
 *   nocall     the model said nothing about this champion
 *   new        newly drafted champion, left out of every score
 *   pending    no pro games scored yet
 */
export type Verdict = 'top10' | 'direction' | 'noise' | 'wrong' | 'nocall' | 'new' | 'pending'

export interface Call {
  row: ChampionRow
  pred: number | null
  dir: Dir | null
  /** 1 is the model's strongest call in `dir`, over the whole pool. */
  rank: number | null
  /** Set when the champion is one of the 10 biggest actual movers in a direction. */
  actualTop: { dir: Dir; rank: number } | null
  verdict: Verdict
}

export interface Derived {
  byName: Map<string, Call>
  /** The model's 10 strongest calls each way, strongest first. */
  fallers: Call[]
  risers: Call[]
  /** Champions the notes changed, split by the model's direction, strongest first. */
  changedFall: Call[]
  changedRise: Call[]
  changedNoCall: Call[]
  /** Actual top-10 movers the model did not have in its top 10 for that direction. */
  missed: Call[]
  changedRight: number
  changedScored: number
}

export const TOP = 10

// Ties break by champion name, as in patch2meta.eval.metrics.patch_topk_precision.
const byValue = (value: (r: ChampionRow) => number, sign: 1 | -1) => (a: ChampionRow, b: ChampionRow) =>
  sign * (value(a) - value(b)) || a.name.localeCompare(b.name)

export function derive(patch: PatchFile, model: string): Derived {
  const pool = patch.champions.filter((r) => !r.isNew)
  const pred = (r: ChampionRow) => r.pred[model] ?? null

  const ranks = new Map<string, { dir: Dir; rank: number }>()
  const called = pool.filter((r) => pred(r) !== null)
  const lists: Record<Dir, ChampionRow[]> = {
    fall: called.filter((r) => pred(r)! < 0).sort(byValue((r) => pred(r)!, 1)),
    rise: called.filter((r) => pred(r)! > 0).sort(byValue((r) => pred(r)!, -1)),
  }
  for (const dir of ['fall', 'rise'] as const)
    lists[dir].forEach((r, i) => ranks.set(r.name, { dir, rank: i + 1 }))

  const actualTop = new Map<string, { dir: Dir; rank: number }>()
  const scored = pool.filter((r) => r.actual)
  for (const [dir, sign] of [['fall', 1], ['rise', -1]] as const)
    [...scored]
      .sort(byValue((r) => r.actual!.delta, sign))
      .slice(0, TOP)
      .forEach((r, i) => actualTop.set(`${dir}:${r.name}`, { dir, rank: i + 1 }))

  const byName = new Map<string, Call>()
  for (const row of patch.champions) {
    const p = pred(row)
    const mine = ranks.get(row.name) ?? null
    const top = mine ? (actualTop.get(`${mine.dir}:${row.name}`) ?? null) : null
    const anyTop = actualTop.get(`fall:${row.name}`) ?? actualTop.get(`rise:${row.name}`) ?? null
    let verdict: Verdict
    if (row.isNew) verdict = 'new'
    else if (p === null || p === 0) verdict = 'nocall'
    else if (!row.actual) verdict = 'pending'
    else if (mine && mine.rank <= TOP && top) verdict = 'top10'
    else if (Math.abs(row.actual.delta) <= row.actual.se) verdict = 'noise'
    else verdict = Math.sign(p) === Math.sign(row.actual.delta) ? 'direction' : 'wrong'
    byName.set(row.name, { row, pred: p, dir: mine?.dir ?? null, rank: mine?.rank ?? null, actualTop: anyTop, verdict })
  }

  const call = (r: ChampionRow) => byName.get(r.name)!
  const fallers = lists.fall.slice(0, TOP).map(call)
  const risers = lists.rise.slice(0, TOP).map(call)
  const changed = patch.champions.filter((r) => r.changed).map(call)
  const changedScored = changed.filter((c) => !c.row.isNew && c.row.actual && c.pred)
  const listed = new Set([...fallers.map((c) => `fall:${c.row.name}`), ...risers.map((c) => `rise:${c.row.name}`)])

  return {
    byName,
    fallers,
    risers,
    changedFall: changed.filter((c) => c.dir === 'fall').sort((a, b) => a.rank! - b.rank!),
    changedRise: changed.filter((c) => c.dir === 'rise').sort((a, b) => a.rank! - b.rank!),
    changedNoCall: changed.filter((c) => c.dir === null),
    missed: [...actualTop.entries()]
      .filter(([key]) => !listed.has(key))
      .map(([key, top]) => ({ ...byName.get(key.slice(key.indexOf(':') + 1))!, actualTop: top }))
      .sort((a, b) => Math.abs(b.row.actual!.delta) - Math.abs(a.row.actual!.delta)),
    changedRight: changedScored.filter((c) => Math.sign(c.pred!) === Math.sign(c.row.actual!.delta)).length,
    changedScored: changedScored.length,
  }
}

/** Top-10 calls of `next` that `prev` did not make in the same direction, and how many calls `next` has. */
export function callsChanged(prev: Derived, next: Derived): { changed: number; total: number } {
  const before = new Set([...prev.fallers.map((c) => `fall:${c.row.name}`), ...prev.risers.map((c) => `rise:${c.row.name}`)])
  const after = [...next.fallers.map((c) => `fall:${c.row.name}`), ...next.risers.map((c) => `rise:${c.row.name}`)]
  return { changed: after.filter((k) => !before.has(k)).length, total: after.length }
}
