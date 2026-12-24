"""Finds the 15 tiles in a picture of the game and works out what each one is."""
from dataclasses import dataclass

import cv2
import numpy as np

from .gamedata import TILE

W, H = 1920, 1080                       # all positions below are for this picture size
COLS = (720, 840, 960, 1080, 1200)      # tile centres
ROWS = (734, 869, 1004)
DOT_ANCHOR = (34, 34)                   # where the rarity dots hang, from the tile centre
TURN_Y = -11.3                          # flipped letters turn around this height
SMALL = 40
MAX_ERROR = 16.0                        # average colour difference (0-255) still called a match

NORMAL, CRYSTAL, STONE, CRACKED, PLAGUE, SPIKE, POISON, WHIRLWIND, DUPLICATOR, FLIPPED = range(10)
RARITY = {c: 0 for c in "ADEGILNORSTU"} | {c: 1 for c in "BCFHMPVWY"} | {c: 2 for c in "JKQXZ"}


@dataclass(frozen=True)
class Tile:
    letter: str
    kind: int = NORMAL
    crystal: int = -1       # 0 citrine, 1 sapphire, 2 ruby, 3 amethyst, 4 diamond


def content_rect(w, h):
    """The game keeps 16:9 and centres it with black bars: (x, y, scale)."""
    s = min(w / W, h / H)
    return (w - W * s) / 2, (h - H * s) / 2, s


def normalise(frame):
    h, w = frame.shape[:2]
    x, y, s = content_rect(w, h)
    x, y = round(x), round(y)
    view = frame[y:y + round(H * s), x:x + round(W * s)]
    if view.shape[:2] != (H, W):
        view = cv2.resize(view, (W, H), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_CUBIC)
    return view


def callout_showing(view):
    """True while the game shows an enemy's details in a white-framed box and waits for you."""
    scene = view[60:720]
    white = cv2.inRange(scene, (226, 226, 226), (255, 255, 255)) // 255
    rows = np.flatnonzero(white.sum(1, dtype=np.int32) >= 200)      # only rows that could hold a line
    if len(rows) < 2:
        return False
    lines = np.zeros_like(white)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (200, 1))
    lines[rows] = cv2.morphologyEx(white[rows], cv2.MORPH_OPEN, kernel)
    boxes = cv2.connectedComponentsWithStats(lines)[2][1:, :3]
    for x, y, w in boxes:
        for x2, y2, w2 in boxes:
            if not 150 < y2 - y < 600 or abs(x - x2) > 14 or abs(w - w2) > 28:
                continue
            inside = scene[y + 10:y2 - 10, x + 15:x + w - 15].max(2)
            sides = [white[y + 20:y2 - 20, max(0, at - 14):at + 14].max(1).mean()
                     for at in (x, x + w)]
            if min(sides) > .9 and np.median(inside) < 50:
                return True
    return False


def _paste(canvas, sprite, ax=0.0, ay=0.0):
    im, left, top = sprite
    x, y = round(TILE / 2 + ax + left), round(TILE / 2 + ay + top)
    h, w = im.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, TILE), min(y + h, TILE)
    part = im[y0 - y:y1 - y, x0 - x:x1 - x]
    dst = canvas[y0:y1, x0:x1]
    dst[:] = part[:, :, :3] + dst * (1 - part[:, :, 3:] / 255)


def _turned(sprite):
    """A letter on a flipped tile: turned half around a point just above the tile's middle."""
    im, left, top = sprite
    h, w = im.shape[:2]
    return im[::-1, ::-1], -(left + w), 2 * TURN_Y - (top + h)


def _coarse(ims):
    """Average blocks of 4x4 pixels: (..., 40, 40, 3) -> (..., 10, 10, 3)."""
    return ims.reshape(*ims.shape[:-3], SMALL // 4, 4, SMALL // 4, 4, ims.shape[-1]).mean((-4, -2))


def _shrink(im):
    return cv2.resize(im, (SMALL, SMALL), interpolation=cv2.INTER_AREA)


class BoardReader:
    def __init__(self, art):
        self.art = art
        self.skin = None
        self._sets = {}

    def _templates(self, skin):
        if skin in self._sets:
            return self._sets[skin]
        looks, masks, tiles = [], [], []
        kinds = [(k, -1, f"tile_bg_type_{skin}_{k:02d}") for k in range(10) if k != CRYSTAL]
        kinds += [(CRYSTAL, c, f"tile_bg_crystal_{c}_0001") for c in range(5)]
        for kind, crystal, name in kinds:
            back = np.full((TILE, TILE, 3), 10, np.float32)
            cover = np.zeros((TILE, TILE, 3), np.float32)
            _paste(back, self.art[name])
            _paste(cover, (np.dstack([np.repeat(self.art[name][0][:, :, 3:], 3, 2),
                                      self.art[name][0][:, :, 3:]]), *self.art[name][1:]))
            mask = (cover[:, :, 0] > 100).astype(np.float32)
            if kind not in (NORMAL, CRYSTAL):       # the turn counter covers this corner
                mask[80:, :40] = 0
            mask = (_shrink(mask) > .99).astype(np.float32)
            for i in range(26):
                letter = chr(65 + i)
                sprite = self.art[f"letter_{skin}_{i:02d}"]
                look = back.copy()
                _paste(look, _turned(sprite) if kind == FLIPPED else sprite)
                _paste(look, self.art[f"letter_rarity_indicator_{RARITY[letter]}"], *DOT_ANCHOR)
                looks.append(_shrink(look))
                masks.append(mask)
                tiles.append(Tile(letter, kind, crystal))
        looks, m = np.stack(looks), np.stack(masks)[..., None]
        rough = (_coarse(m) > .99).astype(np.float32)
        out = (looks, m, m.sum((1, 2, 3)) * 3, tiles,
               _coarse(looks), rough, rough.sum((1, 2, 3)) * 3)
        self._sets[skin] = out
        return out

    def _match(self, crop, skin):
        looks, masks, area, tiles, rough_looks, rough_masks, rough_area = self._templates(skin)
        err = (np.abs(rough_looks - _coarse(crop)) * rough_masks).sum((1, 2, 3)) / rough_area
        near = np.argpartition(err, 24)[:24]        # only compare the likeliest ones in detail
        if err[near].min() > MAX_ERROR * 1.5:
            return 999.0, None
        err = (np.abs(looks[near] - crop) * masks[near]).sum((1, 2, 3)) / area[near]
        i = int(err.argmin())
        return float(err[i]), tiles[near[i]]

    def read(self, view, with_errors=False):
        """view: normalised picture. Returns 15 tiles, None where no tile is recognised."""
        crops = []
        for cy in ROWS:
            for cx in COLS:
                c = view[cy - 60:cy + 60, cx - 60:cx + 60].astype(np.float32)
                crops.append(_shrink(c))
        found = self._read_skin(crops, self.skin) if self.skin else None
        if found is None or sum(e <= MAX_ERROR for e, _ in found) < 5:
            # unknown look, or no board at all: only try other skins if something bright is there
            if np.mean([c.mean() > 60 for c in crops]) < .3:
                found = found or [(999.0, None)] * 15
            else:
                every = {s: self._read_skin(crops, s) for s in range(1, 7)}
                best = min(every, key=lambda s: sum(min(e, 50) for e, _ in every[s]))
                found = every[best]
                if sum(e <= MAX_ERROR for e, _ in found) >= 5:
                    self.skin = best
        tiles = [t if e <= MAX_ERROR else None for e, t in found]
        return (tiles, [e for e, _ in found]) if with_errors else tiles

    def _read_skin(self, crops, skin):
        return [self._match(c, skin) if c.mean() > 25 else (999.0, None) for c in crops]
