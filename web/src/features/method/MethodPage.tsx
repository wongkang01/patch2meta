import type { ReactNode } from 'react'

const ROWS: [term: string, text: ReactNode][] = [
  ['Task', 'For each champion on a new patch, forecast the change in pro draft presence from the patch notes and statistics known before the patch is played.'],
  ['Presence', 'Share of pro games in which a champion is picked or banned. The target is presence on the patch minus presence on the previous pro patch, in percentage points.'],
  ['Pro patch', 'A Riot patch with at least 100 pro games. When pro play skips a Riot patch, its notes are folded into the next pro patch.'],
  ['Forecast time', 'Midnight UTC on the day before release. Model inputs use only games played before it, and mid-patch hotfix notes are stripped.'],
  ['Splits', 'Train 2019 to 2024, dev 2025, test 2026 (19 patches). The test labels were scored on 3 December 2026, after the model freeze, in one logged run plus a second logged read for the graph stage.'],
  ['Score', 'Spearman between forecast and actual change within each patch, averaged over patches, for all, changed and unchanged champions. Intervals resample patches.'],
  ['Top-10 hit', 'A champion in both the model’s 10 strongest calls for a direction and the 10 biggest actual movers in that direction.'],
  ['Right direction, wrong way', 'The sign of the forecast against the sign of the actual change.'],
  ['Within noise', 'The actual change is smaller than its sampling standard error, so the call is neither right nor wrong.'],
  ['Riot intent', 'Buff, nerf or adjust as Riot states it in the notes, labelled by an LLM (0.80 agreement with a 100-block gold set). Shown for context, never a model input for LightGBM.'],
  ['Line arrows', 'Whether a number moved in the champion’s favour, using LightGBM’s sign rule: a shorter cooldown or a lower cost counts as a buff.'],
  ['Rank-only models', 'Mean reversion and the Reddit crowd only order champions. Their rows show a direction and a rank, not a presence forecast.'],
  ['Data', 'Riot patch notes and the LoL Wiki for changes, Leaguepedia (the gptilt dataset to 2025, the Cargo API for 2026 and draft order) for pro games, CommunityDragon for ability text and portraits, Reddit preview threads for the crowd.'],
]

export function MethodPage() {
  return (
    <div className="py-6">
      <h1 className="m-0 font-display text-[30px] leading-tight font-bold">Method</h1>
      <dl className="mt-4 max-w-[900px]">
        {ROWS.map(([term, text]) => (
          <div key={term} className="grid gap-x-6 border-b border-line py-2.5 sm:grid-cols-[200px_1fr]">
            <dt className="label pt-0.5 text-ink">{term}</dt>
            <dd className="m-0 text-ink-2">{text}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-4 max-w-[900px] text-ink-2">
        Code, data and the pre-registered analysis plan:{' '}
        <a href="https://github.com/wongkang01/patch2meta" target="_blank" rel="noreferrer">
          github.com/wongkang01/patch2meta
        </a>
        . SUTD 50.040 Natural Language Processing, 2026.
      </p>
    </div>
  )
}
