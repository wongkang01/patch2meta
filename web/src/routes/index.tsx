import { createFileRoute, redirect } from '@tanstack/react-router'
import { manifestQuery } from '../data/queries'

// The site opens on the latest scored patch.
export const Route = createFileRoute('/')({
  loader: async ({ context }) => {
    const manifest = await context.queryClient.ensureQueryData(manifestQuery)
    throw redirect({ to: '/patch/$patchId', params: { patchId: manifest.defaultPatch }, replace: true })
  },
})
