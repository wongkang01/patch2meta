import { createFileRoute, Link, notFound } from '@tanstack/react-router'
import { manifestQuery, patchQuery, summaryQuery } from '../data/queries'
import { PatchPage } from '../features/patch/PatchPage'
import { validatePatchSearch } from '../features/patch/search'

export const Route = createFileRoute('/patch/$patchId')({
  validateSearch: validatePatchSearch,
  loader: async ({ context: { queryClient }, params: { patchId } }) => {
    const manifest = await queryClient.ensureQueryData(manifestQuery)
    if (!manifest.patches.some((p) => p.id === patchId)) throw notFound()
    await Promise.all([queryClient.ensureQueryData(patchQuery(patchId)), queryClient.ensureQueryData(summaryQuery)])
  },
  component: PatchPage,
  notFoundComponent: () => (
    <p className="py-10 text-ink-2">
      No pro patch with that number in this build. <Link to="/">Go to the latest patch</Link>
    </p>
  ),
})
