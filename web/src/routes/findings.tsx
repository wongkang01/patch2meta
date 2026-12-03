import { createFileRoute } from '@tanstack/react-router'
import { summaryQuery } from '../data/queries'
import { FindingsPage } from '../features/findings/FindingsPage'

export const Route = createFileRoute('/findings')({
  validateSearch: (s: Record<string, unknown>): { split?: 'dev' } => ({ split: s.split === 'dev' ? 'dev' : undefined }),
  loader: ({ context }) => context.queryClient.ensureQueryData(summaryQuery),
  component: FindingsPage,
})
