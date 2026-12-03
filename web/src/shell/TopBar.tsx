import { useSuspenseQuery } from '@tanstack/react-query'
import { Link, useNavigate } from '@tanstack/react-router'
import { type FormEvent, useState } from 'react'
import { manifestQuery } from '../data/queries'
import type { Manifest } from '../data/types.gen'

/**
 * A pro or Riot patch number, a client version, or a Riot patch-notes URL -> the pro patch whose notes
 * cover it and the Riot patch matched. Same rules as the Python look-up table that fills `lookup`.
 */
function resolve(lookup: Manifest['lookup'], query: string): [pro: string, riot: string] | undefined {
  let q = query.trim().toLowerCase()
  if (!q) return undefined
  if (/^https?:\/\/|leagueoflegends\.com/.test(q)) return lookup[q.replace(/[?#].*$/, '').replace(/\/+$/, '').split('/').pop() ?? '']
  q = q.replace(/^(patch|v)\s*/, '')
  const m = q.match(/^(\d+)\.(\d+)$/) // 26.1 -> 26.01, 14.02 -> 14.2
  const keys = m ? [q, `${m[1]}.${m[2]!.padStart(2, '0')}`, `${m[1]}.${Number(m[2])}`] : [q]
  return keys.map((k) => lookup[k]).find(Boolean)
}

function toggleTheme() {
  const root = document.documentElement
  const next = root.dataset.theme === 'light' ? 'dark' : 'light'
  root.dataset.theme = next
  try {
    localStorage.setItem('p2m-theme', next)
  } catch {
    // The choice just does not persist.
  }
}

export function TopBar() {
  const { data: manifest } = useSuspenseQuery(manifestQuery)
  const navigate = useNavigate()
  const [message, setMessage] = useState('')
  const onSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const input = new FormData(e.currentTarget).get('q')
    const query = typeof input === 'string' ? input : ''
    const hit = resolve(manifest.lookup, query)
    if (!hit) return setMessage(query.trim() ? 'No pro patch in this build covers that.' : '')
    setMessage(hit[0] === hit[1] ? '' : `Pro play skipped ${hit[1]}. Its notes are part of pro patch ${hit[0]}.`)
    void navigate({ to: '/patch/$patchId', params: { patchId: hit[0] } })
  }
  const nav = 'label text-[13px] no-underline hover:text-ink [&.active]:text-ink'
  return (
    <header className="sticky top-0 z-10 border-b border-line bg-bg">
      <div className="mx-auto flex h-12 max-w-[1280px] items-center gap-4 px-5 sm:gap-6">
        <Link to="/" className="num text-xl tracking-wide no-underline">
          PATCH2META
        </Link>
        <nav className="flex gap-3 whitespace-nowrap sm:gap-5">
          <Link to="/patch/$patchId" params={{ patchId: manifest.defaultPatch }} activeOptions={{ exact: false }} className={nav}>
            Patch day
          </Link>
          <Link to="/findings" className={nav}>
            Findings
          </Link>
          <Link to="/method" className={nav}>
            Method
          </Link>
        </nav>
        <form onSubmit={onSubmit} className="ml-auto hidden items-center gap-2 md:flex" role="search">
          {message && (
            <span role="status" className="hidden text-xs text-ink-2 md:inline">
              {message}
            </span>
          )}
          <input
            name="q"
            aria-label="Look up a patch by number or Riot patch-notes URL"
            placeholder="26.20 or a Riot notes URL"
            className="w-52 border border-line bg-surface px-2 py-1 text-ink placeholder:text-muted"
          />
          <button type="submit" className="border border-line bg-transparent px-2.5 py-1 text-ink-2 hover:text-ink">
            Go
          </button>
        </form>
        <button type="button" onClick={toggleTheme} aria-label="Switch between dark and light" className="ml-auto md:ml-0 border border-line bg-transparent px-2.5 py-1 text-ink-2 hover:text-ink">
          Theme
        </button>
      </div>
    </header>
  )
}
