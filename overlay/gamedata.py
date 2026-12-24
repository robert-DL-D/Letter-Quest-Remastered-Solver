"""Reads the word list, rule texts and tile art out of the installed game (read-only).

Nothing in the game folder is changed. Results are cached in ~/.letterquest-overlay.
"""
import pickle
import re
import struct
from pathlib import Path

import cv2
import numpy as np

HOME = Path.home() / ".letterquest-overlay"
CACHE = HOME / "gamedata.pkl"
CACHE_VERSION = 2

UNIT = 2.4          # screen pixels per game unit when the picture is 1920x1080
TILE = 120          # tile size in those pixels
_NAME = re.compile(
    rb"(tile_outline|letter_rarity_indicator_\d|letter_\d_\d\d|tile_bg_type_\d_\d\d|tile_bg_crystal_\d_0001)")


def _text_asset(buf, name):
    """Unity TextAsset: [len]name(padded)[len]content."""
    head = struct.pack("<I", len(name)) + name + b"\0" * (-len(name) % 4)
    pos = buf.find(head)
    if pos < 0:
        raise RuntimeError(f"{name.decode()} not found in the game's files")
    pos += len(head)
    size, = struct.unpack_from("<I", buf, pos)
    return buf[pos + 4:pos + 4 + size].decode("utf-8-sig", "replace")


def _sprite_records(buf):
    """tk2d sprite definitions: list of (file offset, name, quad in units, uv quad)."""
    out = []
    mark = b"tile_bg_type_1_00"      # all tile sprites sit close together: skip the other 130 MB
    lo, hi = buf.find(mark) - 200_000, buf.rfind(mark) + 200_000
    for m in _NAME.finditer(buf, max(lo, 0), hi):
        n = len(m[0])
        if struct.unpack_from("<I", buf, m.start() - 4)[0] != n:
            continue
        p = m.end() + (-n % 4)
        blob = buf[p:p + 260]
        for o in range(0, 120, 4):     # positions[4], normals[0], tangents[0], uvs[4]
            if struct.unpack_from("<I", blob, o)[0] == 4 and \
                    struct.unpack_from("<3I", blob, o + 52) == (0, 0, 4):
                pos = np.frombuffer(blob, "<f4", 12, o + 4).reshape(4, 3)[:, :2]
                uv = np.frombuffer(blob, "<f4", 8, o + 64).reshape(4, 2)
                out.append((m.start(), m[0].decode(), pos.copy(), uv.copy()))
                break
    return out


def _collections(records):
    """The same sprites are stored once per art resolution; split into those sets."""
    sets, cur = [], {}
    for _, name, pos, uv in records:
        if name in cur:
            sets.append(cur)
            cur = {}
        cur[name] = (pos, uv)
    sets.append(cur)
    return [s for s in sets if "tile_bg_type_1_00" in s and "letter_1_00" in s]


def _pngs(buf):
    p = 0
    while (p := buf.find(b"\x89PNG\r\n\x1a\n", p)) >= 0:
        size, = struct.unpack_from("<I", buf, p - 4)
        w, h = struct.unpack_from(">II", buf, p + 16)
        if size < 30_000_000:
            yield w, h, p, size
            p += size
        else:
            p += 8


def _cut(atlas, pos, uv):
    """Cut a sprite out upright. Returns (premultiplied BGRA float image, left, top) in pixels
    relative to the sprite's anchor (y down)."""
    h, w = atlas.shape[:2]
    left, right = pos[:, 0].min() * UNIT, pos[:, 0].max() * UNIT
    top, bottom = -pos[:, 1].max() * UNIT, -pos[:, 1].min() * UNIT
    ow, oh = max(1, round(right - left)), max(1, round(bottom - top))
    src = np.float32([[u * w, (1 - v) * h] for u, v in uv])
    dst = np.float32([[x * UNIT - left, -y * UNIT - top] for x, y in pos])
    # average down smoothly: draw at 2x, then shrink
    m = cv2.getAffineTransform(src[:3], dst[:3] * 2)
    big = cv2.warpAffine(atlas, m, (ow * 2, oh * 2), flags=cv2.INTER_LINEAR)
    return cv2.resize(big, (ow, oh), interpolation=cv2.INTER_AREA), float(left), float(top)


def _clean_letter(im):
    """A default-skin letter: dark grey strokes on a transparent background, empty border."""
    alpha = im[:, :, 3]
    solid = alpha > 200
    edge = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    return .08 < solid.mean() < .75 and im[:, :, :3][solid].max() < 130 and edge.mean() < 130


def _find_atlas(buf, sets):
    """Pair a sprite set with its picture: a plain default tile must come out white."""
    best = None
    for s in sets:
        pos, uv = s["tile_bg_type_1_00"]
        span = np.ptp(uv, axis=0)
        for w, h, p, size in _pngs(buf):
            px = span * (w, h)
            scale = px[0] / 50
            if abs(px[0] - px[1]) > 2 or min(abs(scale - k) for k in (1, 2, 3, 4)) > .06:
                continue
            if best and scale <= best[0] + .1:
                continue
            a = cv2.imdecode(np.frombuffer(buf[p:p + size], np.uint8), cv2.IMREAD_UNCHANGED)
            if a is None or a.ndim != 3 or a.shape[2] != 4:
                continue
            a = a.astype(np.float32)
            a[:, :, :3] *= a[:, :, 3:] / 255
            mid = _cut(a, pos, uv)[0][30:90, 30:90]
            if mid.min() > 245 and all(_clean_letter(_cut(a, *s[f"letter_1_{i:02d}"])[0])
                                       for i in range(26)):
                best = (scale, s, a)
    if not best:
        raise RuntimeError("the letter tile artwork was not found in the game's files")
    return best[1], best[2]


def extract(assets_path):
    buf = Path(assets_path).read_bytes()
    words = [w for w in _text_asset(buf, b"wordlist").split() if w.isalpha() and w.isascii()]
    text = {}
    for line in _text_asset(buf, b"Localization").splitlines():
        key, _, val = line.partition(",")
        text[key] = val.strip('"')
    sprites, atlas = _find_atlas(buf, _collections(_sprite_records(buf)))
    art = {n: _cut(atlas, *q) for n, q in sprites.items()}
    return {"version": CACHE_VERSION, "words": words, "text": text, "art": art}


def chest_words(text):
    """The words the treasure chest game picks from."""
    lists = (v for k, v in text.items() if k.startswith("TreasureWordsCategory_"))
    return sorted({w.strip().upper() for v in lists for w in v.split(",") if w.strip()})


def load(assets_path=None):
    stamp = None
    if assets_path:
        st = Path(assets_path).stat()
        stamp = (st.st_size, int(st.st_mtime))
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            data = pickle.load(f)
        if data["version"] == CACHE_VERSION and stamp in (None, data["stamp"]):
            return data
    if not assets_path:
        raise RuntimeError("start the game once so its data can be read")
    data = extract(assets_path)
    data["stamp"] = stamp
    HOME.mkdir(exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(data, f)
    return data
