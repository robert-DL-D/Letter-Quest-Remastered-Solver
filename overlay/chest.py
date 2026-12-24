"""The treasure chest game: reads the hidden word and the letters left, suggests the next letter."""
import math
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .gamedata import TILE
from .vision import MAX_ERROR, _paste, _shrink

# On-screen keyboard: tile centres in the 1920x1080 picture. Used letters disappear.
KEYS = {c: (420 + 120 * col, 717 + 120 * row)
        for row, line in enumerate(("QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"))
        for col, c in enumerate(line)}
SLOT_Y, SLOT_DRIFT = 270, 14            # height of the hidden word, and how far to look around it
MIN_KEYS = 6
MAX_SLOTS = 10
HIDDEN = "."


@dataclass
class Guess:
    letter: str             # best letter to click next
    chance: float           # how likely it is in the word
    words: list             # words that still fit
    pattern: str
    left: frozenset = frozenset()   # letters still on the keyboard
    listed: bool = True     # False: not a known chest word, using the whole dictionary


def suggest(pattern, left, chest_words, all_words=()):
    """pattern: 'S..D..CH'; left: letters still on the keyboard. None if nothing fits."""
    shown = set(pattern) - {HIDDEN}
    gone = {c for c in KEYS if c not in left}

    def fits(w):
        return len(w) == len(pattern) and all(
            (c == p) if p != HIDDEN else (c in left and c not in shown)
            for c, p in zip(w, pattern))

    if HIDDEN not in pattern or not shown <= gone:
        return None
    listed = True
    words = [w for w in chest_words if fits(w)]
    if not words:
        listed = False
        words = [w for w in all_words if fits(w)]
    if not words:
        return None
    best = None
    for c in sorted(left):
        groups = Counter(tuple(i for i, x in enumerate(w) if x == c) for w in words)
        chance = 1 - groups.get((), 0) / len(words)
        if chance:
            spread = -sum(n / len(words) * math.log2(n / len(words)) for n in groups.values())
            # few misses first; then the letter that tells the most about the word
            key = (chance + .1 * spread, c)
            if best is None or key > best[0]:
                best = key, c, chance
    return Guess(best[1], best[2], words, pattern, frozenset(left), listed)


class ChestReader:
    def __init__(self, art):
        self.art, self.skin = art, None
        self._sets = {}
        im, left, top = art["tile_outline"]
        frame = np.zeros((TILE, TILE, 3), np.float32)
        cover = np.zeros((TILE, TILE, 3), np.float32)
        _paste(frame, (im, left, top))
        _paste(cover, (np.dstack([np.repeat(im[:, :, 3:], 3, 2), im[:, :, 3:]]), left, top))
        self.dash = ((cover[:, :, 0] > 250) & (frame.min(2) > 230)).astype(np.float32)

    def _letters(self, skin):
        if skin not in self._sets:
            looks = []
            for i in range(26):
                look = np.full((TILE, TILE, 3), 10, np.float32)
                _paste(look, self.art[f"tile_bg_type_{skin}_00"])
                _paste(look, self.art[f"letter_{skin}_{i:02d}"])
                looks.append(_shrink(look)[3:-3, 3:-3])     # skip the rounded corners
            self._sets[skin] = np.stack(looks)
        return self._sets[skin]

    def _letter_at(self, view, cx, cy, skin):
        c = view[cy - 60:cy + 60, cx - 60:cx + 60]
        if c.shape[:2] != (TILE, TILE):
            return None
        c = _shrink(c.astype(np.float32))[3:-3, 3:-3]
        err = np.abs(self._letters(skin) - c).mean((1, 2, 3))
        i = int(err.argmin())
        return chr(65 + i) if err[i] <= MAX_ERROR else None

    def _keyboard(self, view, skin):
        """Letters left, or None if this isn't the keyboard."""
        left = set()
        for c, (x, y) in KEYS.items():
            if view[y - 40:y + 40:8, x - 40:x + 40:8].mean() < 45:
                continue                # an empty spot
            if self._letter_at(view, x, y, skin) == c:
                left.add(c)
        return left if len(left) >= MIN_KEYS else None

    def _slots(self, view, skin):
        """The word so far, or None while it isn't clearly visible."""
        top = SLOT_Y - 60 - SLOT_DRIFT
        strip = view[top:SLOT_Y + 60 + SLOT_DRIFT].min(2).astype(np.float32)
        err = cv2.matchTemplate(strip, np.full((TILE, TILE), 255, np.float32),
                                cv2.TM_SQDIFF, mask=self.dash) / self.dash.sum()
        x, y = cv2.minMaxLoc(err)[2]
        if err[y, x] > 45 ** 2:
            return None
        cy = top + y + 60

        def read(cx):
            crop = view[cy - 60:cy + 60, cx - 60:cx + 60]
            if crop.shape[:2] != (TILE, TILE):
                return None
            letter = self._letter_at(view, cx, cy, skin)
            if letter:
                return letter
            dash = (np.square(255 - crop.min(2).astype(np.float32)) * self.dash).sum()
            if dash / self.dash.sum() <= 45 ** 2 and crop[30:90, 30:90].mean() < 215:
                return HIDDEN
            return None

        word = read(x + 60)
        if not word:
            return None
        for step in (-TILE, TILE):
            cx = x + 60 + step
            while len(word) <= MAX_SLOTS and (c := read(cx)):
                word = c + word if step < 0 else word + c
                cx += step
        return word if 3 <= len(word) <= MAX_SLOTS else None

    def read(self, view, skin=None):
        """(word so far, letters left) or None. skin: tile look, if already known."""
        q = [view[y - 40:y + 40:8, x - 40:x + 40:8].mean() > 45 for x, y in KEYS.values()]
        if sum(q) < MIN_KEYS:
            return None
        for s in dict.fromkeys(filter(None, (self.skin, skin, *range(1, 7)))):
            left = self._keyboard(view, s)
            if left:
                self.skin = s
                word = self._slots(view, s)
                return (word, left) if word else None
        return None
