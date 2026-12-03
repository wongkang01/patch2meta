import { useSuspenseQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { manifestQuery } from '../data/queries'

/** Square portrait from web/public/champions; a two-letter monogram when the image is missing. */
export function ChampionIcon({ name, size = 32 }: { name: string; size?: number }) {
  const { data } = useSuspenseQuery(manifestQuery)
  const slug = data.champions.find((c) => c.name === name)?.slug
  const [failed, setFailed] = useState(false)
  if (!slug || failed)
    return (
      <span
        aria-hidden
        className="num inline-flex shrink-0 items-center justify-center bg-raised text-ink-2"
        style={{ width: size, height: size, fontSize: size * 0.42, borderRadius: 2 }}
      >
        {name.replace(/[^A-Za-z]/g, '').slice(0, 2)}
      </span>
    )
  return (
    <img
      src={`${import.meta.env.BASE_URL}champions/${slug}.webp`}
      alt=""
      width={size}
      height={size}
      loading="lazy"
      decoding="async"
      onError={() => setFailed(true)}
      className="shrink-0 bg-raised"
      style={{ borderRadius: 2 }}
    />
  )
}
