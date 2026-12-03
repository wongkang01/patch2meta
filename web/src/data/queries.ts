import { queryOptions } from '@tanstack/react-query'
import type { Manifest, PatchFile, Summary } from './types.gen'

// The files are written by `python -m patch2meta.demo.export` and never change within a build.
async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`${import.meta.env.BASE_URL}data/${path}`)
  if (!res.ok) throw new Error(`${path}: ${res.status}`)
  return (await res.json()) as T
}

export const manifestQuery = queryOptions({
  queryKey: ['manifest'],
  queryFn: () => getJson<Manifest>('manifest.json'),
  staleTime: Infinity,
})

export const summaryQuery = queryOptions({
  queryKey: ['summary'],
  queryFn: () => getJson<Summary>('summary.json'),
  staleTime: Infinity,
})

export const patchQuery = (id: string) =>
  queryOptions({
    queryKey: ['patch', id],
    queryFn: () => getJson<PatchFile>(`patches/${id}.json`),
    staleTime: Infinity,
  })
