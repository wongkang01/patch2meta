# Block labelling guideline

Every `ChangeBlock` (one heading in a patch's notes) gets two labels: a **change type** and a **stated intent**.
The labels describe the notes, not pro play: never use what you know about later metas.
Both humans and the LLM label from this page; `patch2meta.labels.llm` puts this page in the prompt.

## Change type (`ChangeType`)

Pick by the block's kind first, then by what changed.

| Kind | Labels allowed | Rule |
|---|---|---|
| champion | `number_tweak`, `mechanic`, `rework`, `bug_fix` | see below |
| item | `item`, `bug_fix` | `item` unless every gameplay line is a bug fix |
| rune | `rune`, `bug_fix` | `rune` unless every gameplay line is a bug fix |
| system | `map_objective`, `bug_fix` | `map_objective` for every system block (objectives, map, minions, turrets, economy, summoner spells, combat rules, base stats) unless every gameplay line is a bug fix |

For champions:

- `number_tweak`: only values change (damage, ratios, cooldowns, costs, base stats, durations, ranges).
  Removing or adding a number to an existing effect, such as a new cap, still counts as a number if the effect works the same way.
- `mechanic`: how something works changes: a new or removed effect, a new interaction, a changed targeting rule, a recast, a new scaling *type* (flat to % health).
  **Mixed blocks (numbers plus a mechanic change) are `mechanic`.**
  Lines tagged "New Effect", "Removed" or "Old Effect / New Effect" usually signal a mechanic, unless the new effect is cosmetic or a bug fix.
- `rework`: several abilities are redesigned at once, or Riot calls it a rework, relaunch, visual and gameplay update, or "kit update".
  A large set of numbers across every ability is still `number_tweak`; a rework changes what the abilities *do*.
- `bug_fix`: every gameplay line is a bug fix (tag "Bug Fix" or the rationale says the change fixes a bug).
  If a block has a bug fix and any balance change, label the balance change.

Cosmetic lines (VFX, SFX, splash art, icons, tooltips, skin prices) never decide the type.
A block made only of cosmetic lines and bug fixes is `bug_fix`.

## Intent (`Intent`)

Intent is what Riot **says** it is doing, not what you expect to happen.

- `buff`: Riot says the target gets stronger ("buffs", "she's been struggling", "we're giving him more…").
- `nerf`: Riot says it gets weaker ("nerfs", "too strong", "taking him down a peg").
- `shift`: Riot says power moves without a net direction: early to late game, one role or build to another, damage to durability.
  If Riot moves power **and** says the net is a nerf or a buff, use `nerf` or `buff`: the stated net wins.
- `fix_qol`: bug fixes, clarity, quality of life, consistency, or tooltip and visual cleanup, with no stated power goal.
- `unclear`: Riot gives no rationale and the numbers point both ways, or the rationale names no direction.

When there is no rationale, read the direction from the numbers.
All lines point one way: `buff` or `nerf`. Lower is better for cooldowns, costs, cast times and mana; higher is better for damage, ratios, stats, durations of your own effects.
Lines point both ways: `unclear`.
A rework with no stated direction is `shift` when Riot says it moves power around, otherwise `unclear`.

## Worked examples

1. **26.21 Caitlyn**: passive AD and crit ratios reduced, Q base damage increased.
   Rationale: "it's time to nerf her… moving some of her power from her full build headshots into her early game Q damage."
   → `number_tweak`, `nerf`. The numbers go both ways but Riot states a nerf, and the stated net beats `shift`.
2. **14.2 Jax**: E damage and health ratio reduced; new effect: empowered attack and passive now hit structures for 50%.
   Rationale: "taking him down a peg… his early laning is too strong."
   → `mechanic` (a new effect plus numbers), `nerf`.
3. **14.4 Rek'Sai**: every ability adjusted, passive healing redesigned, base regeneration cut.
   Rationale: "Rek'Sai tends to feel non-functional… the primary buffs are substantially snappier tunnel usage…"
   → `rework`, `buff`.
4. **14.1 Amplifying Tome**: cost reduced to 400 from 435; build path changed.
   Rationale is about removed items, not the tome.
   → `item`, `buff` (cheaper, no stated direction, all numbers point one way).
5. **14.1 Combat rules**: armor penetration no longer scales with level; omnivamp healing rules changed.
   No rationale; changes go both ways.
   → `map_objective`, `unclear`.
6. **9.1 Alistar**: only "ability icon HUD now shows the remaining duration" lines.
   → `bug_fix`, `fix_qol` (cosmetic and UI only).
7. **9.1 Ashe**: E now grants assist credit; Q icon flashes at max stacks.
   Rationale: "adding some personal reward for Hawkshots… (The Q change is a quality of life improvement.)"
   → `mechanic`, `buff` (assist credit is a new effect that rewards her).
8. **A champion with no rationale**: Q damage up, W cooldown up.
   → `number_tweak`, `unclear` (numbers point both ways).
9. **A champion with one line, "Fixed a bug where R did not apply Grievous Wounds"**.
   → `bug_fix`, `fix_qol`. The fix makes her stronger in practice, but Riot frames it as a fix.
10. **26.06 Shyvana, "Full Relaunch"**, with only undocumented base stat lines listed.
    → `rework`, `unclear`.

## Confidence

The LLM also gives a confidence from 0 to 1 that both labels are right.
Use about 0.9 when the rationale states the direction and the lines leave no doubt about the type, about 0.6 when one label is a judgment call, and under 0.5 when the block is ambiguous on both.
