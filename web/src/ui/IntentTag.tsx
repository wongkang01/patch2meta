// Riot's stated intent for a changed champion, in neutral ink: colour is kept for what happened in pro play.
const TAGS: Record<string, [glyph: string, label: string]> = {
  buff: ['▲', 'Buff'],
  nerf: ['▼', 'Nerf'],
}
const ADJUST: [string, string] = ['◆', 'Adjust']

export function IntentTag({ intent, changed }: { intent: string | null; changed: boolean }) {
  if (!changed) return null
  const [glyph, label] = (intent ? TAGS[intent] : undefined) ?? ADJUST
  return (
    <span className="label inline-flex items-center gap-1 whitespace-nowrap text-[11px] text-ink" title={`Riot's stated intent: ${intent ?? 'not labelled'}`}>
      <span aria-hidden className="text-[8px]">
        {glyph}
      </span>
      {label}
    </span>
  )
}
