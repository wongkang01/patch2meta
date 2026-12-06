# Data Statement: Patch2Meta

Long-form data statement following Bender & Friedman (2018) and the 2021 guide by McMillan-Major, Bender & Friedman.
Every placeholder must be filled in before release; `patch2meta.release.hf --push` refuses to upload while any remain.

## Header

- **Dataset title:** Patch2Meta
- **Dataset curators:** Wong Kang, Jovita Eliana Djoyohadikusumo, Elisha Tan Kai Yi, Fazeelathunnisa D/O Jafar Sathik Basha, and Hugo Chen (SUTD 50.040 Natural Language Processing, September 2026 term)
- **Dataset version:** `changes.jsonl` v5, `block_labels.jsonl` v2, `gold_labels.jsonl` v1, champion-patch labels v2 (see `data/processed/MANIFEST.md` for file hashes)
- **Data statement authors:** Wong Kang, Jovita Eliana Djoyohadikusumo, Elisha Tan Kai Yi, Fazeelathunnisa D/O Jafar Sathik Basha, and Hugo Chen
- **Data statement version:** 1.0, 2026-12-03
- **Contact:** Wong Kang (<kang_wong@mymail.sutd.edu.sg>), Jovita Eliana Djoyohadikusumo (<jovitaeliana_djoyohadikusumo@mymail.sutd.edu.sg>), Elisha Tan Kai Yi (<elisha_tan@mymail.sutd.edu.sg>), Fazeelathunnisa D/O Jafar Sathik Basha (<fazeelathunnisa_jafarsathikbasha@mymail.sutd.edu.sg>), Hugo Chen (<hugo_chen@mymail.sutd.edu.sg>); or https://github.com/wongkang01/patch2meta/issues
- **Citation:** Wong Kang, Jovita Eliana Djoyohadikusumo, Elisha Tan Kai Yi, Fazeelathunnisa D/O Jafar Sathik Basha, and Hugo Chen (2026). *Patch2Meta: Forecasting League of Legends Pro Meta Shifts from Patch Notes*. SUTD 50.040 Natural Language Processing project. https://github.com/wongkang01/patch2meta

## Executive summary

Patch2Meta pairs every League of Legends patch note from patch 9.1 (January 2019) to 26.23 (November 2026) with what professional teams drafted afterwards.
The text is the official English (en-US) patch notes written by Riot Games, split into 9,075 blocks (one per champion, item, rune or system heading) with 26,787 change lines and, for 5,304 of the 6,445 gameplay blocks, Riot's own rationale for the change.
Each block carries a change type and Riot's stated intent (buff, nerf, shift, …). Qwen3-32B labelled the 6,445 gameplay blocks and a fixed rule the other 2,630. The LLM labels were checked against a 100-block gold set agreed by two project members: 53 labels where one member's blind labels and a second LLM labelling agreed, and 47 reviewed by the second member against the guideline, with the first member agreeing to each final label.
The target is the change in each champion's pro draft presence (share of pro games in which it was picked or banned) from the previous pro patch, built from 109,095 pro games.
It was built to study whether a model can forecast how the pro meta shifts from the notes alone, before teams play the patch.

## Curation rationale

- **Why these texts:** patch notes are the only public, patch-day description of what changes. The project asks how much the prose (especially Riot's stated rationale) adds over the parsed numbers, so every patch since 9.1 is included and nothing is selected by outcome.
- **Unit:** one block per heading in a patch's notes, because pro presence is per champion and most notes are organised per champion, item, rune or system.
- **Patches:** 192 Riot patches with parsed notes in `changes.jsonl` (194 rows in `patch_map.csv`, including hotfix sub-patches `10.16b` and `10.25b`). Pro patches with fewer than 100 pro games (20) are merged with the next one: a pro patch then covers every Riot patch since the previous kept pro patch (174 kept pro patches; 173 with a prior kept patch for Δpresence).
- **Splits:** 2019–2024 train (130 pro patches), 2025 dev (24), 2026 test (19); the latest pro patch, 26.22, has no split yet. The release includes the 2026 test labels, published after the test run on 2026-12-03.
- **Pro games:** all tournaments with patch information, 2019-01-12 to 2026-11-16, 2,402 tournaments. Major-league-only results are a secondary analysis, not a separate file.

## Documentation for source datasets

| Source | What is used | License / terms |
|---|---|---|
| [LoL Wiki version pages](https://wiki.leagueoflegends.com/en-us/V9.22) | Change lines in templated wikitext; patch chain and release dates | CC BY-SA |
| [Riot patch notes, en-us](https://www.leagueoflegends.com/en-us/news/tags/patch-notes/) | The same lines plus Riot's rationale prose; Wayback Machine captures as a fallback | © Riot Games, used under Riot's "Legal Jibber Jabber" policy; not CC BY-SA |
| gptilt pro-games dataset on Hugging Face (from Leaguepedia) | 96,835 pro games with picks and bans | CC BY-SA 3.0 |
| [Leaguepedia Cargo API](https://lol.fandom.com/) | 12,260 further pro games, draft order | CC BY-SA 3.0 |

Reddit preview threads (Arctic Shift) were used for a crowd baseline in the project but are **not** part of the release.

## Language varieties

- **BCP-47:** `en-US`.
- **Description:** edited, professional English written for players. Change lines are terse and formulaic ("Q - Cooldown: 10/9/8 ⇒ 9/8/7 seconds"), with heavy game jargon and abbreviations (AD, AP, CDR, MR, "on-hit"). Rationale text is informal, conversational marketing-adjacent prose ("we're taking him down a peg"). Other locales of the notes are not included.

## Speaker demographic

- The patch notes are written and edited by Riot Games staff (game designers, balance team and editors). Authors are not credited per patch, so no individual demographic information is known or inferred.
- Change lines on the wiki are transcribed by volunteer wiki editors; their demographics are unknown.
- Pro game records are compiled by Leaguepedia volunteers. Only aggregates per champion and patch are released; no player or team identities are in the release files.

## Annotator demographic

Every block has one `change_type` and one `intent` label, following `docs/labelling-guideline.md` (both labels describe what Riot *says*, not what later happened in pro play).

| `labeller` | Blocks | Who |
|---|---|---|
| `qwen/qwen3-32b` | 6,445 gameplay blocks | LLM via OpenRouter, given the guideline, 10 blocks per request |
| `rule` | 2,630 blocks with no gameplay line | Fixed rule: `bug_fix` / `fix_qol` |
| `human` | 100 sampled gameplay blocks | One project member (Person 5), labelled before seeing LLM labels |
| `gold` | the same 100 blocks | Agreed by two project members: Person 5 labelled the blocks blind and Claude Opus 5.5 labelled them independently. The 53 labels on which they agreed were kept. Person 1 reviewed the other 47 against the guideline, keeping the Opus label in some cases and proposing a different label in others, and Person 5 agreed to each final label |

Agreement on the 100 gold blocks:

| | Change type | Intent |
|---|---|---|
| `human` vs `gold` | 0.94 (κ 0.92) | 0.74 (κ 0.65) |
| `qwen/qwen3-32b` vs `human` (fully LLM-independent) | 0.95 (κ 0.94) | 0.69 (κ 0.58) |
| `qwen/qwen3-32b` vs `gold` | 0.95 (κ 0.94) | 0.80 (κ 0.73) |

Every gold label is agreed by both members, but because the Opus labels were among the candidates, the gold set is not fully independent of LLM judgement; `qwen/qwen3-32b` vs `human` is the fully independent comparison.

Human annotators (self-reported, optional; leave a field out rather than guess):

- Person 5 (Hugo Chen): SUTD student, fluent in English, League of Legends player familiar with pro play (age range and solo-queue rank not self-reported).
- Person 1 (Wong Kang): SUTD student, fluent in English, League of Legends player familiar with pro play (age range and solo-queue rank not self-reported).

Annotators are students on the project team and were not paid separately.

## Speech situation and text characteristics

- **Time and place:** published by Riot about every two weeks, January 2019 to November 2026, on leagueoflegends.com.
- **Modality:** written, edited, asynchronous, one-to-many.
- **Intended audience:** the whole player base; pro teams read the same notes.
- **Purpose:** to inform players of changes and, in the rationale, to justify them. Rationale text is persuasive and can understate or overstate the size of a change.
- **Mid-patch updates:** Riot adds "Mid-Patch Updates" sections after publishing. They are stripped from the model inputs so that only patch-day information is used.

## Preprocessing and data formatting

- Notes are parsed from the wiki wikitext into blocks and lines. Each line keeps the old and new values as written, a mean relative change across ranks (`rel_change`, null when values are not comparable), the wiki's tag (e.g. "New Effect", "Bug Fix") and a `gameplay` flag (false for cosmetic, tooltip and UI-only lines).
- Riot's rationale is attached per block by matching the Riot page's cards to wiki blocks (`notes/riot.py`), with a content-matching fallback (`notes/content_match.py`, v5). 1,141 gameplay blocks have no rationale, mostly because Riot gave none.
- Presence on a pro patch is (picks + bans) / games. The target is its change from the previous kept pro patch (`delta_presence`). Fearless-draft games are flagged per game (26,872 games, mostly from 2025 on, when major leagues adopted it), and each pro patch carries its Fearless share.
- About 1.2% of pro games whose patch could not be determined were dropped.
- Files are JSON Lines and Parquet; schemas are the pydantic models in `src/patch2meta/schema.py`. Each change block links back to its wiki page (`wiki_url`) and Riot page (`riot_url`).

## Capture quality

- The parser was audited against the Riot pages; 386 confirmed rationale errors were fixed in v4 and 712 missing rationales recovered in v5. Some rationale may still be attached to the wrong block on pages with unusual layouts.
- Wiki transcriptions can differ from Riot's page (rounding, omitted lines). Riot also edits published notes; the captured version is the one live when it was fetched, with Wayback captures where a page had disappeared.
- Leagues play on different patches at the same time, so mapping games to patches relies on the patch recorded per game.

## Limitations

- English only, and only Riot's official framing of each change; community analysis is not included.
- Pro play only. Solo-queue win and pick rates are not included, and pro presence reflects team strategy, draft rules and tournament schedules as well as champion strength.
- The 2025 switch to Fearless draft in many leagues changes presence for reasons unrelated to the notes; models should use the Fearless share.
- `intent` records what Riot *says*, which can disagree with the actual effect of a change.
- LLM labels are noisy, intent more so than change type (see agreement above).
- Small pro patches are merged into the next one, so one row can reflect several Riot patches.

## Metadata

- **License:** CC BY-SA 4.0 for everything derived from the wiki and Leaguepedia. Riot's rationale text remains Riot's property and is included for research under Riot's terms; the release can be built without it (`--no-rationale`), keeping only `riot_url` links.
- **Annotation guideline:** `docs/labelling-guideline.md`.
- **Code:** https://github.com/wongkang01/patch2meta

## Disclosures and ethical review

- **Funding:** none; a university course project.
- **Personal data:** no personal data is released. Pro games contain team and tournament names, but the release has only champion-level aggregates.
- **LLM use:** block labels are produced by an LLM (Qwen3-32B). Claude Opus 5.5 labelled the 100 gold blocks as a second opinion for the human review that produced the gold set.
- **Ethical review:** Not required by the SUTD 50.040 course for public, non-personal game and patch-note data.

## Glossary

- **Presence:** share of a patch's pro games in which a champion was picked or banned.
- **Pro patch:** a Riot patch with at least 100 pro games, plus any skipped Riot patches since the previous one.
- **Fearless draft:** a series format where champions picked in earlier games cannot be picked again in the same series—by either team under Hard Fearless (the 2025–2026 major-league standard), or by the same team under earlier Soft Fearless formats.
- **Block:** one heading in a patch's notes (a champion, item, rune or system), with its change lines and rationale.
