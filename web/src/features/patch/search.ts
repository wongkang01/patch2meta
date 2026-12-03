/** URL state of the patch page. Absent keys mean the default: LightGBM, the changed lens, reality shown. */
export interface PatchSearch {
  model?: string
  lens?: 'pool'
  state?: 'forecast'
  champ?: string
}

export function validatePatchSearch(s: Record<string, unknown>): PatchSearch {
  return {
    model: typeof s.model === 'string' ? s.model : undefined,
    lens: s.lens === 'pool' ? 'pool' : undefined,
    state: s.state === 'forecast' ? 'forecast' : undefined,
    champ: typeof s.champ === 'string' ? s.champ : undefined,
  }
}
