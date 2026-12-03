import type { QueryClient } from '@tanstack/react-query'
import { createRootRouteWithContext, Link, Outlet } from '@tanstack/react-router'
import { manifestQuery } from '../data/queries'
import { TopBar } from '../shell/TopBar'

export const Route = createRootRouteWithContext<{ queryClient: QueryClient }>()({
  loader: ({ context }) => context.queryClient.ensureQueryData(manifestQuery),
  component: Shell,
  notFoundComponent: () => (
    <p className="py-10 text-ink-2">
      Nothing here. <Link to="/">Back to the latest patch</Link>
    </p>
  ),
  errorComponent: ({ error }) => <p className="p-10 text-ink-2">Could not load the demo data: {error instanceof Error ? error.message : String(error)}</p>,
})

function Shell() {
  return (
    <>
      <TopBar />
      <main className="mx-auto max-w-[1280px] px-5">
        <Outlet />
      </main>
      <footer className="mx-auto max-w-[1280px] px-5 pt-10 pb-8 text-xs text-muted">
        Patch notes and rationale text are Riot Games' and are quoted from the official notes for research. Champion portraits via CommunityDragon. Patch2Meta is not
        endorsed by Riot Games.
      </footer>
    </>
  )
}
