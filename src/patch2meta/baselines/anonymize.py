"""Champion and ability anonymization for the contamination study (docs/analysis-plan.md §6).

Champion names become Champion_01, Champion_02, ... with a fresh random order in every patch, so an id carries
no identity across patches. Champion ability names become Ability_Q / Ability_W / Ability_E / Ability_R /
Ability_P (passive); an ability whose slot is never stated in the notes becomes Ability_X. Slots are learnt
from lines that state them ("Q - Ranger's Focus") anywhere in changes.jsonl and applied to bare mentions
("Ranger's Focus") in lines and rationale.

Items, runes, summoner spells and objectives keep their names. Riot's prose can still give a champion away
indirectly (a lore reference, a unique mechanic), so `leaks` reports any champion name the scrub missed.
"""

import random
import re
from collections import Counter, defaultdict

from patch2meta.schema import ChangeBlock

SLOT = re.compile(r"^\s*(Passive|Innate|[QWER])\s*[-–:]\s*(.+?)\s*$")
SLOT_NAME = {"Passive": "P", "Innate": "P"}

# Shorter names Riot uses in prose for champions with long or punctuated names.
ALIASES = {
    "Dr. Mundo": ["Mundo"],
    "Jarvan IV": ["Jarvan"],
    "Nunu & Willump": ["Nunu", "Willump"],
    "Renata Glasc": ["Renata"],
    "Aurelion Sol": ["Aurelion", "ASol"],
    "Miss Fortune": ["MF"],
    "Twisted Fate": ["TF"],
    "Master Yi": ["Yi"],
    "Lee Sin": ["Lee"],
    "Tahm Kench": ["Tahm", "Kench"],
    "Xin Zhao": ["Xin"],
    "Kog'Maw": ["Kog"],
    "Cho'Gath": ["Cho"],
    "Kha'Zix": ["Kha"],
    "Rek'Sai": ["Rek"],
}
MIN_ABILITY_LEN = 4  # shorter "names" are too likely to be ordinary words


def ability_slots(blocks: list[ChangeBlock]) -> dict[str, str]:
    """Ability name -> slot letter, from champion lines that state the slot. Names seen with two slots
    (reworks moving an ability) keep the most frequent one."""
    seen: dict[str, Counter] = defaultdict(Counter)
    bare: set[str] = set()
    for b in blocks:
        if b.kind != "champion":
            continue
        for line in b.lines:
            if not line.ability:
                continue
            m = SLOT.match(line.ability)
            if m:
                seen[m.group(2)][SLOT_NAME.get(m.group(1), m.group(1))] += 1
            else:
                bare.add(line.ability.strip())
    slots = {name: c.most_common(1)[0][0] for name, c in seen.items()}
    for name in bare - slots.keys():
        slots[name] = "X"
    return {n: s for n, s in slots.items() if len(n) >= MIN_ABILITY_LEN}


def _pattern(names: list[str]) -> re.Pattern:
    # longest first so "Jarvan IV" wins over "Jarvan"; lookarounds instead of \b for names ending in "."
    # (a following "'s" is fine: "Ahri's" -> "Champion_007's")
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<![\w'])(?:{alt})(?!\w)")


class Anonymizer:
    def __init__(self, champions: list[str], blocks: list[ChangeBlock]):
        self.champions = sorted(champions)
        self.slots = ability_slots(blocks)
        champ_set = set(self.champions)
        # champion lines sometimes name an item or objective in their ability field; those, and abilities
        # sharing a champion's name, are not scrubbed as abilities
        other = {b.name for b in blocks if b.kind != "champion"}
        self.slots = {n: s for n, s in self.slots.items() if n not in champ_set | other}
        self._alias_of = {a: c for c, al in ALIASES.items() if c in champ_set for a in al}
        for c in self.champions:  # Riot also writes Kai'sa, Vel'koz
            if "'" in c:
                head, tail = c.split("'", 1)
                self._alias_of.setdefault(f"{head}'{tail.lower()}", c)
        self._champ_re = _pattern(self.champions + list(self._alias_of))
        self._ability_re = _pattern(list(self.slots))

    def mapping(self, patch: str, seed: int = 0) -> dict[str, str]:
        """Champion -> Champion_NN, shuffled per patch with a fixed seed so reruns give the same ids."""
        order = self.champions[:]
        random.Random(f"{seed}:{patch}").shuffle(order)
        return {c: f"Champion_{i + 1:03d}" for i, c in enumerate(order)}

    def text(self, s: str, mapping: dict[str, str], abilities: bool = True) -> str:
        """Scrub one piece of prompt text: abilities first (their names can contain champion names).
        Pass abilities=False for item, rune and system blocks, whose names can match an ability's."""
        s = s.replace("\u2019", "'").replace("\u2018", "'")  # Riot writes Kog\u2019Maw; the list has Kog'Maw
        # slot prefixes stay, so "Q - Boomerang Blade" becomes "Q - Ability_Q"
        if abilities:
            s = self._ability_re.sub(lambda m: f"Ability_{self.slots[m.group(0)]}", s)
        return self._champ_re.sub(lambda m: mapping[self._alias_of.get(m.group(0), m.group(0))], s)

    def leaks(self, s: str) -> list[str]:
        """Champion names (or aliases) still present in scrubbed text."""
        s = s.replace("\u2019", "'").replace("\u2018", "'")
        return sorted({m.group(0) for m in self._champ_re.finditer(s)})
