"""Reads the enemy box (right) and the recent words (left) with Windows' own text recognition."""
import asyncio
import functools
import re

import cv2

from .solver import Modifier

ENEMY_BOX = (1540, 675, 1908, 1062)     # left, top, right, bottom in the 1920x1080 picture
RECENT_BOX = (25, 675, 390, 812)

_FACTORS = {"no": 0.0, "half": .5, "double": 2, "triple": 3, "quadruple": 4, "quintuple": 5}
_LETTER_RULES = {4, 5, 12, 23, 24, 27}
_LOOKALIKES = ("litI1|!", "oO0", "sS5", "B8", "uv", "ec")     # often mixed up in the game's font


@functools.lru_cache(None)
def _swap_cost(a, b):
    if a == b:
        return 0
    if any(a in group and b in group for group in _LOOKALIKES):
        return .3
    return .5 if a.lower() == b.lower() else 1


def misread(wanted, text):
    """How badly `wanted` would have to be misread to appear somewhere in `text`.
    0 = it is there exactly. Spaces don't count."""
    wanted, text = wanted.replace(" ", ""), text.replace(" ", "")
    row = [0] * (len(text) + 1)             # may start anywhere in the text...
    for i, a in enumerate(wanted, 1):
        costs = [_swap_cost(a, b) for b in text]
        diagonal, left, new = row[0], i, [i]
        for up, cost in zip(row[1:], costs):
            best = diagonal + cost
            if up < best - 1:
                best = up + 1
            if left < best - 1:
                best = left + 1
            new.append(best)
            diagonal, left = up, best
        row = new
    return min(row)                         # ...and end anywhere


def crop(view, box):
    x0, y0, x1, y1 = box
    return view[y0:y1, x0:x1]


def read_lines(image):
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter
    im = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    w = DataWriter()
    w.write_bytes(im.tobytes())
    bmp = SoftwareBitmap.create_copy_from_buffer(
        w.detach_buffer(), BitmapPixelFormat.BGRA8, im.shape[1], im.shape[0])

    async def go():
        engine = OcrEngine.try_create_from_user_profile_languages()
        return await engine.recognize_async(bmp)
    return [line.text for line in asyncio.run(go()).lines]


class ModifierParser:
    """Turns the game's weakness sentences into rules, using the game's own sentence templates."""

    def __init__(self, text):
        self.rules = []
        self.templates = {}
        for n in range(1, 28):
            t = text.get(f"EnemyModifierDesc_{n}")
            if not t:
                continue
            self.templates[n] = t
            value = r"['\"‘’]?([A-Z0-9l|])['\"‘’]?" if n in _LETTER_RULES else r"([0-9lIOS]+)"
            p = re.escape(t).replace(r"\ ", r"\s+")
            p = p.replace(re.escape("[value1]"), r"(\w+)")
            p = p.replace(re.escape("[value2]"), value).replace(re.escape("[value3]"), value)
            # the sentence must not go on ("containing the letter A" / "... or more")
            self.rules.append((n, "[value1]" in t, re.compile(p + r"(?!\w)", re.I)))

    def parse(self, lines):
        """Returns (modifier, warning)."""
        joined = " ".join(lines)
        best = None
        for n, has_factor, pattern in self.rules:
            m = pattern.search(joined)
            if m and (best is None or len(m[0]) > len(best[1][0])):
                best = n, m, has_factor
        if best:
            n, m, has_factor = best
            values = list(m.groups())
            factor = 1.0
            if has_factor:
                word = values.pop(0).lower()
                digits = re.match(r"(\d+)x$", word)
                factor = float(digits[1]) if digits else _FACTORS.get(word)
                if factor is None:
                    return self._closest(joined)
            conv = self._letter if n in _LETTER_RULES else self._number
            values = [conv(v) for v in values] + [None, None]
            return Modifier(n, factor, values[0], values[1], m[0]), ""
        return self._closest(joined)

    def _closest(self, text):
        """Best guess when the text was misread: the game's own sentence that is nearest to it."""
        unread = Modifier(), "Enemy has a rule I couldn't read; ranking ignores it"
        if misread("damage from words", text) > 4 and misread("letter words", text) > 2:
            return Modifier(), ""           # just a description, no rule
        names = {**_FACTORS, **{f"{n}x": float(n) for n in range(6, 11)}}
        found = []

        def ending(n):                      # the part after "... damage" tells the rules apart
            t = re.sub(r"\[value\d\]", "", self.templates[n])
            return misread(t.partition("damage")[2], text) / len(t)
        for n in sorted(self.templates, key=ending)[:8]:
            t = self.templates[n]
            for name, factor in (names.items() if "[value1]" in t else ((None, 1.0),)):
                s = t.replace("[value1]", name or "")
                blank = re.sub(r"\[value[23]\]", "", s)
                found.append((misread(blank, text) / len(blank), n, factor, s))
        found.sort()
        score, n, factor, s = found[0]
        if score > .12 or found[1][0] - score < .01:
            return unread
        values = []
        for key in ("[value2]", "[value3]"):
            if key not in s:
                values.append(None)
                continue
            options = [chr(65 + i) for i in range(26)] if n in _LETTER_RULES else range(1, 16)
            rest = s.replace("[value3]", "") if key == "[value2]" else s
            ranked = sorted((misread(rest.replace(key, str(o)), text), i, o)
                            for i, o in enumerate(options))
            if ranked[1][0] - ranked[0][0] < .15:
                return unread               # can't tell which letter or number it is
            values.append(ranked[0][2])
            s = s.replace(key, str(ranked[0][2]))
        return Modifier(n, factor, values[0], values[1], s), ""

    @staticmethod
    def _letter(v):
        return {"0": "O", "1": "I", "l": "I", "|": "I", "5": "S", "8": "B"}.get(v, v.upper())

    @staticmethod
    def _number(v):
        return int(v.translate(str.maketrans("lIOS", "1105")))


def parse_recent(lines):
    """[(WORD, damage), ...] newest first."""
    out = []
    for line in lines:
        m = re.match(r"\s*([A-Za-z]+)\s*[:;.]\s*([\dOlI,]+)\s+dam", line)
        if m:
            n = m[2].replace(",", "").translate(str.maketrans("OlI", "011"))
            out.append((m[1].upper(), int(n)))
    return out
