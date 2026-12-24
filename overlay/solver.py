"""Finds the words the tiles can spell and predicts their damage with the game's own formula."""
from dataclasses import dataclass, field

import numpy as np

from .vision import CRACKED, CRYSTAL, PLAGUE, POISON, SPIKE, STONE

# Values from the game's data files.
LETTER_VALUE = {c: 1.0 for c in "ADEGILNORSTU"} | {c: 1.25 for c in "BCFHMP"} | \
    {c: 1.5 for c in "VWY"} | {"J": 1.75, "K": 1.75, "X": 2.0, "Z": 2.0, "Q": 2.75}
LENGTH_DAMAGE = (0, 5, 10, 20, 26, 32, 39, 47, 56, 66, 77, 89, 102, 116, 131, 147, 164, 182, 201,
                 221, 242, 264, 288, 316, 346, 378, 412, 448, 486)
CRYSTAL_BONUS = (20, 30, 40, 50, 75)    # percent, by crystal colour
VOWELS = set("AEIOU")
MIN_LENGTH = 3
# When you type a letter, the game picks the tile with the highest priority (by tile kind),
# going down each column from the left.
TYPING_PRIORITY = (3, 5, -10, 1, 2, 0, 0, 4, 4, 4)
CORNERS = {0, 4, 10, 14}


@dataclass
class Rules:
    """Things that change damage but are not visible on the tiles (see rules.json)."""
    double_letters: float = 0
    ends_in_s: float = 0
    contains_qua: float = 0
    palindrome: float = 0
    six_or_more: float = 0
    per_t: float = 0
    crystal_boost: float = 0
    min_length: int = 0
    max_length: int = 0
    banned_letters: str = ""


@dataclass
class Modifier:
    """An enemy weakness: number of the game's rule, damage factor and its values."""
    rule: int = 0
    factor: float = 1.0
    a: object = None
    b: object = None
    text: str = ""


@dataclass
class Play:
    word: str
    tiles: list
    damage: float           # before the player's own damage multiplier
    hp_cost: str = ""
    order: tuple = field(default=(), repr=False)


def base_damage(length):
    lo = int(length)
    hi = min(lo + 1, len(LENGTH_DAMAGE) - 1)
    return LENGTH_DAMAGE[lo] + (LENGTH_DAMAGE[hi] - LENGTH_DAMAGE[lo]) * (length - lo)


def enemy_factor(m, word, used, tiles):
    """Damage factor for the enemy's weakness (rule numbers are the game's own)."""
    r = m.rule
    if not r:
        return 1.0
    n, a = len(word), m.a
    double = any(x == y for x, y in zip(word, word[1:]))
    vowels = sum(c in VOWELS for c in word)
    corner = sum(i in CORNERS for i in used)
    top, bottom = sum(i < 5 for i in used), sum(i >= 10 for i in used)
    crystals = sum(tiles[i].kind == CRYSTAL for i in used)
    starts = word[0] in VOWELS
    tests = {
        1: lambda: n == a, 2: lambda: n >= a, 3: lambda: n <= a, 4: lambda: a in word,
        5: lambda: a in word and m.b in word, 6: lambda: double, 7: lambda: vowels >= a,
        8: lambda: starts, 9: lambda: starts, 10: lambda: not starts, 11: lambda: not starts,
        12: lambda: word[-1] == a, 13: lambda: corner >= a, 14: lambda: corner >= a,
        15: lambda: top >= a, 16: lambda: top >= a, 17: lambda: bottom >= a,
        18: lambda: bottom >= a, 19: lambda: crystals >= a, 20: lambda: crystals >= a,
        21: lambda: n == a, 22: lambda: n <= a, 23: lambda: a in word,
        24: lambda: a in word and m.b in word, 25: lambda: double, 26: lambda: vowels >= a,
        27: lambda: word[-1] == a}
    only = r in (9, 11, 14, 16, 18, 20) or r >= 21
    hit = tests[r]()
    if only:
        return 1.0 if hit else 0.0
    return m.factor if hit else 1.0


def damage_length(used, tiles):
    return sum(LETTER_VALUE[tiles[i].letter] for i in used
               if tiles[i].kind not in (CRACKED, PLAGUE))


def word_damage(word, used, tiles, rules, modifier):
    if (rules.min_length and len(word) < rules.min_length) or \
            (rules.max_length and len(word) > rules.max_length):
        return 0.0
    length = damage_length(used, tiles)
    bonus = sum(CRYSTAL_BONUS[tiles[i].crystal] for i in used if tiles[i].kind == CRYSTAL)
    bonus *= 1 + rules.crystal_boost / 100
    if any(x == y for x, y in zip(word, word[1:])):
        bonus += rules.double_letters
    bonus += rules.ends_in_s * (word[-1] == "S")
    bonus += rules.contains_qua * ("QUA" in word)
    bonus += rules.palindrome * (word == word[::-1])
    bonus += rules.six_or_more * (len(word) >= 6)
    bonus += rules.per_t * word.count("T")
    return base_damage(length) * (1 + bonus / 100) * enemy_factor(modifier, word, used, tiles)


class Solver:
    def __init__(self, words):
        self.words = sorted({w for w in words if MIN_LENGTH <= len(w) <= 15})
        self.known = set(self.words)
        codes = np.frombuffer("".join(w.ljust(15) for w in self.words).encode(), np.uint8)
        codes = codes.reshape(-1, 15)
        self.counts = np.stack([(codes == 65 + i).sum(1) for i in range(26)], 1).astype(np.uint8)

    def best(self, tiles, rules=None, modifier=None, top=5, gems=False, typed=False):
        """gems: most gems first (gem pile). typed: use the tiles the game itself
        picks when the word is typed instead of clicked."""
        rules, modifier = rules or Rules(), modifier or Modifier()
        banned = set(rules.banned_letters.upper())
        by_letter = {}
        for i, t in enumerate(tiles):
            if t and t.kind != STONE and t.letter not in banned:
                by_letter.setdefault(t.letter, []).append(i)
        have = np.array([len(by_letter.get(chr(65 + i), ())) for i in range(26)], np.uint8)
        fits = np.flatnonzero((self.counts <= have).all(1))

        spot = set()        # tiles that help with a position-based weakness
        if modifier.rule in (13, 14):
            spot = CORNERS
        elif modifier.rule in (15, 16):
            spot = set(range(5))
        elif modifier.rule in (17, 18):
            spot = set(range(10, 15))

        def worth(i):       # which of several equal letters to use first
            t = tiles[i]
            hurts = t.kind in (SPIKE, POISON)
            crystal = CRYSTAL_BONUS[t.crystal] if t.kind == CRYSTAL else 0
            return t.kind not in (CRACKED, PLAGUE), crystal, not hurts

        orders = [{c: sorted(v, key=worth, reverse=True) for c, v in by_letter.items()}]
        if typed:
            orders = [{c: sorted(v, key=lambda i: (-TYPING_PRIORITY[tiles[i].kind], i % 5, i))
                       for c, v in by_letter.items()}]
        elif spot:
            orders.append({c: sorted(v, key=lambda i: (i in spot, *worth(i)), reverse=True)
                           for c, v in by_letter.items()})
        plays = []
        for w in (self.words[i] for i in fits):
            options = []
            for order in orders:
                seen, used = {}, []
                for c in w:
                    k = seen.get(c, 0)
                    used.append(order[c][k])
                    seen[c] = k + 1
                spikes = sum(tiles[i].kind == SPIKE for i in used)
                poison = sum(tiles[i].kind == POISON for i in used)
                d = word_damage(w, used, tiles, rules, modifier)
                cost = " ".join(filter(None, (f"-{20 * spikes} HP" if spikes else "",
                                              f"-{5 * poison}% HP" if poison else "")))
                order = (-d, spikes + poison, len(w), w)
                if gems:        # gem drops ignore crystals, books and upgrades
                    order = (-base_damage(damage_length(used, tiles)), *order[1:])
                options.append(Play(w, used, d, cost, order))
            plays.append(min(options, key=lambda p: p.order))
        plays.sort(key=lambda p: p.order)
        return plays[:top]

    def score(self, word, tiles, rules, modifier):
        """Predicted damage of one particular word, or None if these tiles can't spell it."""
        one = Solver.__new__(Solver)
        one.words = [word]
        one.counts = np.array([[word.count(chr(65 + i)) for i in range(26)]], np.uint8)
        plays = one.best(tiles, rules, modifier, 1)
        return plays[0].damage if plays else None
