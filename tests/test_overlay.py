import json
import os
import random
import re
import tempfile
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from overlay import chest, gamedata, vision
from overlay.autotype import AutoTyper
from overlay.engine import Calibration, Engine, View
from overlay.panel import ModifierParser, parse_recent
from overlay.solver import Modifier, Rules, Solver, base_damage, word_damage
from overlay.vision import Tile
from overlay.wordlist import START, Settings, WordList, load_position

DATA = gamedata.load()
SOLVER = Solver(DATA["words"])


def board(text, **special):
    tiles = [Tile(c) for c in text]
    for k, t in special.items():
        tiles[int(k[1:])] = t
    return tiles


def draw(tiles, skin=1, scale=1.0, counter=True):
    """A synthetic 1920x1080 picture with this board on it."""
    view = np.full((1080, 1920, 3), 12, np.uint8)
    for i, t in enumerate(tiles):
        if t is None:
            continue
        c = np.full((120, 120, 3), 10, np.float32)
        name = f"tile_bg_crystal_{t.crystal}_0001" if t.kind == 1 else \
            f"tile_bg_type_{skin}_{t.kind:02d}"
        vision._paste(c, DATA["art"][name])
        letter = DATA["art"][f"letter_{skin}_{ord(t.letter) - 65:02d}"]
        vision._paste(c, vision._turned(letter) if t.kind == 9 else letter)
        vision._paste(c, DATA["art"][f"letter_rarity_indicator_{vision.RARITY[t.letter]}"], 34, 34)
        if t.kind > 1 and counter:
            c = c.clip(0, 255).astype(np.uint8).copy()
            cv2.putText(c, "3", (14, 104), 0, .8, (255, 255, 255), 3)
        x, y = vision.COLS[i % 5], vision.ROWS[i // 5]
        view[y - 60:y + 60, x - 60:x + 60] = c.clip(0, 255).astype(np.uint8)
    if scale != 1:
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return view


class Reading(unittest.TestCase):
    def check_skin(self, skin):
        """Every letter on every kind of tile."""
        rng = random.Random(skin)
        every = [Tile(chr(65 + i), k) for i in range(26) for k in range(10) if k != 1]
        every += [Tile(chr(65 + i), 1, c) for i in range(26) for c in range(5)]
        rng.shuffle(every)
        reader = vision.BoardReader(DATA["art"])
        for n in range(0, len(every), 15):
            tiles = (every + every[:15])[n:n + 15]
            self.assertEqual(reader.read(draw(tiles, skin)), tiles)

    def test_flipped_tiles_from_the_game(self):
        view = draw([None] * 15)
        real = cv2.imread(str(Path(__file__).with_name("flipped_tiles.png")))   # W, Q, W
        for i, slot in enumerate((4, 9, 14)):
            x, y = vision.COLS[slot % 5], vision.ROWS[slot // 5]
            view[y - 60:y + 60, x - 60:x + 60] = real[:, i * 120:i * 120 + 120]
        reader = vision.BoardReader(DATA["art"])
        reader.skin = 1
        got = reader.read(view)
        self.assertEqual([got[i] for i in (4, 9, 14)], [Tile("W", 9), Tile("Q", 9), Tile("W", 9)])

    def test_other_window_sizes(self):
        tiles = board("QUICKZEBRAJVWXM", _3=Tile("C", 1, 2))
        for scale in (.5, .667, 1.333):
            view = draw(tiles, scale=scale)
            bars = cv2.copyMakeBorder(view, 37, 37, 0, 0, cv2.BORDER_CONSTANT)
            got = vision.BoardReader(DATA["art"]).read(vision.normalise(bars))
            self.assertEqual(got, tiles, f"scale {scale}")

    def test_gaps_and_no_board(self):
        tiles = board("ADMAOAAORLEELRU")
        tiles[4] = tiles[9] = None
        reader = vision.BoardReader(DATA["art"])
        self.assertEqual(reader.read(draw(tiles)), tiles)
        noise = np.random.default_rng(1).integers(0, 255, (1080, 1920, 3), np.uint8)
        for view in (noise, np.full((1080, 1920, 3), 255, np.uint8), np.zeros_like(noise)):
            self.assertEqual(reader.read(view), [None] * 15)


for _skin in range(1, 7):
    setattr(Reading, f"test_skin_{_skin}", lambda self, k=_skin: self.check_skin(k))


class Damage(unittest.TestCase):
    def test_formula_against_the_game(self):
        # seen in the game: Aerodrome 82 (from the first screenshot's board, multiplier ~1.19)
        self.assertEqual(base_damage(9.25), 68.75)
        self.assertEqual(round(base_damage(9.25) * 1.19), 82)

    def test_best_word(self):
        plays = SOLVER.best(board("ADMAOAAORLEELRU"))
        self.assertAlmostEqual(plays[0].damage, 68.75)
        self.assertIn("AERODROME", [p.word for p in plays])

    def test_matches_brute_force(self):
        rng = random.Random(4)
        for _ in range(3):
            letters = "".join(rng.choices("EEEAAIIOONNRRTTLSUDGBCMPFHVWYKJXQZ", k=15))
            fits = [w for w in SOLVER.words if all(letters.count(c) >= w.count(c) for c in set(w))]
            t = board(letters)
            top = max(sum(1 for _ in w) and word_damage(
                w, [letters.index(c) for c in w], t, Rules(), Modifier()) for w in fits)
            self.assertAlmostEqual(SOLVER.best(t)[0].damage, top)

    def test_tiles_are_spelled_and_not_reused(self):
        t = board("ADMAOAAORLEELRU")
        for p in SOLVER.best(t, top=50):
            self.assertEqual("".join(t[i].letter for i in p.tiles), p.word)
            self.assertEqual(len(set(p.tiles)), len(p.tiles))

    def test_special_tiles(self):
        t = board("CATAVVVVVVVVVVV", _1=Tile("A", 3))
        self.assertAlmostEqual(SOLVER.score("CAT", t, Rules(), Modifier()),
                               base_damage(3.25))                       # avoids the cracked A
        t = board("CATAVVVVVVVVVVV", _3=Tile("A", 1, 4))
        self.assertAlmostEqual(SOLVER.score("CAT", t, Rules(), Modifier()),
                               base_damage(3.25) * 1.75)                # picks the diamond A
        t = board("CATVVVVVVVVVVVV", _1=Tile("A", 2))
        self.assertEqual([p for p in SOLVER.best(t) if "A" in p.word], [])   # stone
        t = board("CATVVVVVVVVVVVV", _1=Tile("A", 5))
        self.assertEqual(SOLVER.best(t)[0].hp_cost, "-20 HP")

    def test_rules(self):
        t = board("ADMAOAAORLEELRU")
        self.assertTrue(all(len(p.word) <= 4 for p in SOLVER.best(t, Rules(max_length=4))))
        self.assertTrue(all("A" not in p.word for p in SOLVER.best(t, Rules(banned_letters="a"))))
        self.assertAlmostEqual(SOLVER.best(t, Rules(six_or_more=50))[0].damage, 68.75 * 1.5)


class Enemy(unittest.TestCase):
    P = ModifierParser(DATA["text"])

    def test_every_game_rule_is_understood(self):
        letters = {4, 5, 12, 23, 24, 27}
        for n in range(1, 28):
            s = DATA["text"][f"EnemyModifierDesc_{n}"].replace("[value1]", "triple")
            s = s.replace("[value2]", "R" if n in letters else "5").replace("[value3]", "E")
            words = s.split()
            m, warn = self.P.parse(["Mr. Ghost", " ".join(words[:5]), " ".join(words[5:]), "80/80"])
            self.assertEqual((m.rule, warn), (n, ""), s)
            self.assertIn(m.a, ("R", 5, None))
            SOLVER.best(board("ADMAOAAORLEELRU"), modifier=m)

    def test_effect(self):
        t = board("ADMAOAAORLEELRU")
        m, _ = self.P.parse(["Only takes damage from words that", "end with the letter M"])
        self.assertTrue(all(p.word.endswith("M") for p in SOLVER.best(t, modifier=m)))
        m, _ = self.P.parse(["Takes no damage from words that", "are 5 or more letters"])
        self.assertLess(len(SOLVER.best(t, modifier=m)[0].word), 5)
        m, _ = self.P.parse(["Only takes damage from words that contain 4 or more corner letters"])
        best = SOLVER.best(t, modifier=m)[0]
        self.assertGreater(best.damage, 0)
        self.assertEqual(len({0, 4, 10, 14} & set(best.tiles)), 4)

    def test_misread_text(self):
        m, warn = self.P.parse(["Just Bunny", "1350/1350", "53", "050 30", "Takes quadruple damage",
                                "from words that contain", "doubte tetters"])      # really happened
        self.assertEqual((m.rule, m.factor, warn), (6, 4, ""))

    def check_misreads(self, rules):
        """Every rule, with typical reading mistakes in it, is understood correctly."""
        rng, wrong, unread, total = random.Random(3), [], 0, 0
        swaps = {"l": "tI1", "t": "l", "i": "l", "o": "0", "e": "c", "u": "v"}
        names = {0: "no", .5: "half", 2: "double", 4: "quadruple", 7: "7x"}
        for n in rules:
            for factor, name in names.items():
                t = DATA["text"][f"EnemyModifierDesc_{n}"]
                a, b = (rng.choice("AEKLIRSTZ"), rng.choice("BDMOQ")) if n in (
                    4, 5, 12, 23, 24, 27) else (rng.randint(2, 12), None)
                clean = t.replace("[value1]", name)
                parts = re.split(r"(\[value[23]\])", clean)
                for i, part in enumerate(parts):
                    if part.startswith("[value"):
                        parts[i] = str(a if part == "[value2]" else b)
                        continue
                    chars = list(part)
                    for k in range(len(chars)):
                        if chars[k] in swaps and rng.random() < .12:
                            chars[k] = rng.choice(swaps[chars[k]])
                        elif rng.random() < .015:
                            chars[k] += " "
                    parts[i] = "".join(chars)
                m, warn = self.P.parse(["Mr. Ghost", "He has 3 cats", "80/80", "".join(parts)])
                total += 1
                unread += bool(warn)
                right = m.rule == n and (("[value1]" not in t) or m.factor == factor) and \
                    ("[value2]" not in t or m.a == a) and ("[value3]" not in t or m.b == b)
                if not right and not warn:
                    wrong.append(("".join(parts), m))
        self.assertEqual(wrong, [])
        self.assertLessEqual(unread, total * .05)

    def test_misreads_first_half(self):
        self.check_misreads(range(1, 14))

    def test_misreads_second_half(self):
        self.check_misreads(range(14, 28))

    def test_descriptions_are_not_rules(self):
        for k, t in DATA["text"].items():
            if re.match(r"(Enemy|Boss|Miniboss)\w*Desc|GemPileDetails", k) and "Modifier" not in k:
                self.assertEqual(self.P.parse(t.split("\\n"))[1], "", t)
                self.assertEqual(self.P.parse(t.split("\\n"))[0].rule, 0, t)

    def test_unreadable_rule_warns(self):
        m, warn = self.P.parse(["Takes dxuble damage from wrds"])
        self.assertEqual(m.rule, 0)
        self.assertTrue(warn)
        self.assertEqual(self.P.parse(["Spends her time knitting"])[1], "")


class Status(unittest.TestCase):
    def test_what_the_status_says(self):
        with tempfile.TemporaryDirectory() as d:
            e = Engine(DATA, Calibration(Path(d) / "c"), Path(d) / "none",
                       ocr=lambda im: ["Mr. Ghost"])
            blank = np.zeros((1080, 1920, 3), np.uint8)
            t = board("ADMAOAAORLEELRU")

            def after(frame, times=1):
                for _ in range(times):
                    e.step(frame)
                return e.status
            self.assertEqual(after(blank), ("wait", "No letters on screen"))
            self.assertEqual(after(draw(t)), ("wait", "Reading the letters"))
            self.assertEqual(after(draw(t)), ("wait", "Reading the enemy"))
            self.assertEqual(after(draw(t), 5), ("ok", "Ready"))
            self.assertEqual(after(blank), ("wait", "Waiting for your turn"))
            odd = draw(board("TTTTTEEEEESSSSS"))
            odd[680:790, 670:770] = (0, 200, 0)
            after(odd)
            e.odd_since -= 3
            self.assertEqual(after(odd), ("stop", "Can't read 1 of the 15 tiles"))
            self.assertEqual(after(draw(board("BBCCDDFFGGHHJJK")), 2),
                             ("stop", "No word fits. Swap the letters"))
            self.assertEqual(after(draw_chest("GIRAFFE"), 2)[0], "ok")

    def test_boss_info_box(self):
        view = draw(board("ADMAOAAORLEELRU"))
        self.assertFalse(vision.callout_showing(view))
        cv2.rectangle(view, (1330, 280), (1645, 645), (15, 15, 15), -1)
        cv2.rectangle(view, (1330, 280), (1645, 645), (255, 255, 255), 5)
        self.assertTrue(vision.callout_showing(view))


class Flow(unittest.TestCase):
    def test_picking_letters_and_learning(self):
        with tempfile.TemporaryDirectory() as d:
            lines = {"recent": ["Recent Words:"]}
            cal = Calibration(Path(d) / "c.json")
            e = Engine(DATA, cal, Path(d) / "none.json",
                       ocr=lambda im: lines["recent"] if im.shape[0] < 200 else [])
            t = board("ADMAOAAORLEELRU")
            full = draw(t)
            e.step(full)
            first = e.step(full)
            self.assertAlmostEqual(first.plays[0].damage, 68.75)
            picked = draw([None if i in (0, 10) else x for i, x in enumerate(t)])
            v = e.step(picked)
            self.assertEqual(v.plays, first.plays)
            self.assertFalse(v.present[0])
            nxt = draw(board("TTTTTEEEEESSSSS"))
            nxt[680:800, 30:380] = 200      # the recent words box now shows something new
            lines["recent"] = ["Recent Words:", "Aerodrome: 82 damage"]
            for _ in range(3):
                v = e.step(nxt)
            self.assertAlmostEqual(v.multiplier, 82 / 68.75)
            self.assertTrue(all(set(p.word) <= set("TES") for p in v.plays))
            self.assertIsNone(e.step(np.zeros_like(full)))

    def test_recent_words(self):
        self.assertEqual(parse_recent(["Recent Words:", "Fab: 37 damage", "Tan: 28 damage"]),
                         [("FAB", 37), ("TAN", 28)])


class GemPile(unittest.TestCase):
    def test_most_gems_ignores_bonuses(self):
        t = board("CATLINEVVVVVVVV", _0=Tile("C", 1, 4))        # a diamond C: +75% damage
        solver = Solver(["CAT", "LATIN", "ENTAIL"])
        self.assertEqual([p.word for p in solver.best(t, gems=True)], ["ENTAIL", "LATIN", "CAT"])
        t = board("CATLINEVVVVVVVV", _0=Tile("C", 1, 4), _6=Tile("E", 3))    # cracked: E adds nothing
        self.assertEqual(solver.best(t, Rules(ends_in_s=50), gems=True)[0].word, "LATIN")
        solver = Solver(["CATE", "LINE", "ALINE"])
        t = board("CATLINEVVVVVVVV", _0=Tile("C", 1, 4))
        self.assertEqual(solver.best(t)[0].word, "CATE")
        self.assertEqual(solver.best(t, gems=True)[0].word, "ALINE")

    def test_only_at_the_pile_and_ignores_length_limits(self):
        with tempfile.TemporaryDirectory() as d:
            rules = Path(d) / "rules.json"
            rules.write_text('{"max_length": 4}')
            text = ["Pile of Gems", "Spell a word to attack"]
            e = Engine(DATA, Calibration(Path(d) / "c"), rules, ocr=lambda im: list(text))
            frame = draw(board("ODWARQEXHFOYEJN"))
            for _ in range(6):
                v = e.step(frame)
            self.assertTrue(v.ready)
            best = SOLVER.best(board("ODWARQEXHFOYEJN"), gems=True)[0]
            self.assertEqual(v.plays[0].word, best.word)
            self.assertGreater(v.plays[0].damage, 0)
            text[:] = ["Mr. Ghost", "He says pile of things"]
            frame = frame.copy()
            frame[700:760, 1560:1880] = 200
            self.assertFalse(e.step(frame).ready)       # new enemy: not read yet
            for _ in range(6):
                v = e.step(frame)
            self.assertLessEqual(len(v.plays[0].word), 4)


class Typing(unittest.TestCase):
    def setUp(self):
        self.sent, self.now, self.front, self.held = [], 0, 7, False
        self.t = AutoTyper(lambda: 7, self.sent.append, lambda: self.front, lambda: self.held,
                           lambda: self.now, lambda s: None)
        self.t.toggle()

    def view(self, text="ADMAOAAORLEELRU", missing=(), ready=True):
        t = board(text)
        return View(SOLVER.best(t, typed=True), [i not in missing for i in range(15)],
                    board=tuple(t), ready=ready)

    def typed(self):
        out, self.sent[:] = "".join(self.sent), []
        return out

    def test_types_each_word_once(self):
        v = self.view()
        self.t.offer(self.view(ready=False))
        self.assertEqual(self.typed(), "")
        self.t.offer(v)
        self.assertEqual(self.typed(), v.plays[0].word)
        self.t.offer(self.view(missing=(0, 1)))
        self.now = 10
        self.t.offer(v)                                 # you cleared the word: not typed again
        self.assertEqual(self.typed(), "")
        self.t.offer(self.view("TTTTTEEEEESSSSS"))
        self.assertTrue(self.typed())

    def picked(self, word):
        """The board with the tiles of this word taken off it."""
        t, gone = board("ADMAOAAORLEELRU"), []
        for c in word:
            gone.append(next(i for i in range(15) if t[i].letter == c and i not in gone))
        return self.view(missing=gone)

    def test_attacks_once_the_word_is_complete(self):
        word = self.view().plays[0].word
        self.t.offer(self.view())
        self.assertEqual(self.typed(), word)
        self.t.offer(self.picked(word[:-1]))            # a letter is still missing
        self.assertEqual(self.typed(), "")
        self.t.offer(self.picked(word))
        self.assertEqual(self.typed(), "\r")
        self.t.offer(self.picked(word))
        self.assertEqual(self.typed(), "")
        for self.now in (2, 3, 5, 6.5, 7):              # ignored: again, then every 4 seconds
            self.t.offer(self.picked(word))
        self.assertEqual(self.typed(), "\r\r")
        self.assertEqual(self.t.status[0], "wait")

    def test_never_attacks_with_your_own_letters(self):
        word = self.view().plays[0].word
        self.t.offer(self.picked(word))                 # you picked it, auto mode didn't
        self.t.toggle()
        self.t.toggle()
        self.t.offer(self.view())
        self.typed()
        self.t.offer(self.picked("ROAD"))               # you changed the word
        self.front = 3
        self.t.offer(self.picked(word))                 # another window is active
        self.front = 7
        self.t.toggle()
        self.t.offer(self.picked(word))                 # switched off
        self.t.toggle()
        self.t.offer(self.picked(word))                 # back on: that word isn't its own now
        self.assertEqual(self.typed(), "")

    def test_keeps_trying_if_ignored(self):
        for self.now in (0, 1, 2, 4, 5, 6.5, 7, 11):
            self.t.offer(self.view())
        self.assertEqual(self.typed(), self.view().plays[0].word * 4)
        self.assertIn("isn't reacting", self.t.status[1])

    def test_closes_the_boss_info_and_continues(self):
        v = self.view()
        self.t.offer(v)                                 # typed, but the box had just opened
        self.typed()
        for self.now in (1, 1.2, 1.4):
            self.t.offer(v, callout=True)
        self.assertEqual(self.typed(), "\r")            # pressed once, not every time
        self.assertEqual(self.t.status, ("work", "Closing the enemy info"))
        self.t.offer(v)
        self.assertEqual(self.typed(), v.plays[0].word)
        self.t.toggle()
        self.t.offer(v, callout=True)                   # auto mode off: never touches it
        self.assertEqual((self.typed(), self.t.status), ("", None))

    def test_status_explains_pauses(self):
        self.t.offer(self.view())
        self.assertIn("Typing", self.t.status[1])
        self.now = 5
        self.t.offer(self.picked("ROAD"))
        self.assertIn("other letters", self.t.status[1])
        self.t.offer(self.view())
        self.assertIn("cleared", self.t.status[1])
        self.held = True
        self.t.offer(self.view())
        self.assertIn("Shift", self.t.status[1])
        self.held, self.front = False, 3
        self.t.offer(self.view())
        self.assertIn("settings", self.t.status[1])

    def test_never_types_elsewhere_or_when_off(self):
        self.front = 3
        self.t.offer(self.view())
        self.front, self.held = 7, True
        self.t.offer(self.view())
        self.held = False
        self.t.toggle()
        self.t.offer(self.view())
        self.assertEqual(self.typed(), "")
        self.t.toggle()
        self.t.offer(self.view(missing=(4,)))           # you already started a word
        self.assertEqual(self.typed(), "")

    def test_stops_when_you_switch_window(self):
        def press(c):
            self.sent.append(c)
            self.front = 3 if len(self.sent) == 2 else 7
        self.t.press = press
        self.t.offer(self.view())
        self.assertEqual(len(self.typed()), 2)

    def test_chest_letter(self):
        left = set(chest.KEYS)
        g = chest.suggest("." * 7, left, CHEST_WORDS)
        for _ in range(2):
            self.t.offer(View(guess=g, ready=True))
        self.assertEqual(self.typed(), g.letter)
        g = chest.suggest("." * 7, left - {g.letter}, CHEST_WORDS)
        self.t.offer(View(guess=g, ready=True))
        self.assertEqual(self.typed(), g.letter)

    def test_ranks_by_the_tiles_the_game_picks(self):
        rules, none = Rules(), Modifier()
        t = board("CATAVVVVVVVVVVV", _1=Tile("A", 3), _3=Tile("A", 5))     # cracked, spike
        cat = [p for p in SOLVER.best(t, rules, none, 99, typed=True) if p.word == "CAT"][0]
        self.assertEqual(cat.tiles, [0, 1, 2])
        t = board("AVVVVAVVVVCTVVV")                    # down the column first
        cat = [p for p in SOLVER.best(t, rules, none, 99, typed=True) if p.word == "CAT"][0]
        self.assertEqual(cat.tiles, [10, 0, 11])
        t = board("VAVVVAVVVVCTVVV")
        cat = [p for p in SOLVER.best(t, rules, none, 99, typed=True) if p.word == "CAT"][0]
        self.assertEqual(cat.tiles, [10, 5, 11])


CHEST_WORDS = gamedata.chest_words(DATA["text"])


def draw_chest(word, used="", skin=1, x=617, shade=70):
    """The chest game: `used` letters are gone from the keyboard and shown in the word."""
    view = np.full((1080, 1920, 3), 30, np.uint8)
    view[180:640] = np.random.default_rng(2).integers(20, shade, (460, 1920, 3), np.uint8)

    def tile(cx, cy, letter):
        c = view[cy - 60:cy + 60, cx - 60:cx + 60].astype(np.float32)
        if letter:
            vision._paste(c, DATA["art"][f"tile_bg_type_{skin}_00"])
            vision._paste(c, DATA["art"][f"letter_{skin}_{ord(letter) - 65:02d}"])
        else:
            vision._paste(c, DATA["art"]["tile_outline"])
        view[cy - 60:cy + 60, cx - 60:cx + 60] = c.clip(0, 255).astype(np.uint8)
    for c, at in chest.KEYS.items():
        if c not in used:
            tile(*at, c)
    for i, c in enumerate(word):
        tile(x + 120 * i, chest.SLOT_Y, c if c in used else "")
    return view


class Chest(unittest.TestCase):
    def test_reads_word_and_letters(self):
        cases = [("GIRAFFE", ""), ("GIRAFFE", "EFX"), ("ELEPHANT", "ET"), ("CHEESECAKE", "CKZQ"),
                 ("BIKINI", "BIN")]
        for skin in range(1, 7):
            reader = chest.ChestReader(DATA["art"])
            for n, (word, used) in enumerate(cases):
                want = "".join(c if c in used else "." for c in word)
                got = reader.read(draw_chest(word, used, skin, 500 + 37 * n))
                self.assertEqual(got, (want, set(chest.KEYS) - set(used)), f"skin {skin}")

    def test_not_confused_with_battle(self):
        reader = chest.ChestReader(DATA["art"])
        self.assertIsNone(reader.read(draw(board("ADMAOAAORLEELRU"))))
        self.assertIsNone(reader.read(np.full((1080, 1920, 3), 255, np.uint8)))
        self.assertEqual(vision.BoardReader(DATA["art"]).read(draw_chest("GIRAFFE")), [None] * 15)

    def test_every_chest_word_is_solved(self):
        misses = []
        for w in CHEST_WORDS:
            left, seen, miss = set(chest.KEYS), "." * len(w), 0
            while "." in seen:
                g = chest.suggest(seen, left, CHEST_WORDS)
                self.assertIn(w, g.words)
                left.remove(g.letter)
                miss += g.letter not in w
                seen = "".join("." if c in left else c for c in w)
            misses.append(miss)
        self.assertLess(sum(misses) / len(misses), 1)
        self.assertLess(max(misses), 6)

    def test_unknown_word_uses_dictionary(self):
        g = chest.suggest("Z.ZZ.VA", set(chest.KEYS) - set("ZVA"), CHEST_WORDS, SOLVER.words)
        self.assertEqual((g.words, g.listed), (["ZYZZYVA"], False))
        self.assertIsNone(chest.suggest("QQQ.QQ", set("ABC"), CHEST_WORDS, SOLVER.words))

    def test_flow(self):
        with tempfile.TemporaryDirectory() as d:
            e = Engine(DATA, Calibration(Path(d) / "c"), Path(d) / "none", ocr=lambda im: [])
            self.assertIsNone(e.step(draw_chest("GIRAFFE")))
            first = e.step(draw_chest("GIRAFFE"))
            self.assertIn("GIRAFFE", first.guess.words)
            blank = np.full((1080, 1920, 3), 30, np.uint8)
            self.assertIs(e.step(blank), first)             # a flicker keeps the suggestion
            for _ in range(2):
                v = e.step(draw_chest("GIRAFFE", "FG"))
            self.assertEqual(v.guess.words, ["GIRAFFE"])
            for _ in range(5):
                v = e.step(blank)
            self.assertIsNone(v)
            for _ in range(2):
                v = e.step(draw(board("ADMAOAAORLEELRU")))
            self.assertIsNone(v.guess)
            self.assertTrue(v.plays)


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "file.json"
        self.typer = AutoTyper(lambda: 1)
        self.view = View(SOLVER.best(board("ADMAOAAORLEELRU")))

    @staticmethod
    def mouse(widget, kind, x, y):
        """Send a mouse event at a screen position."""
        at = QPointF(x, y)
        held = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
        button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
        QApplication.sendEvent(widget, QMouseEvent(
            kind, at - QPointF(widget.pos()), at, button, held, Qt.NoModifier))

    def drag(self, w, dx, dy):
        x, y = w.x() + 30, w.y() + 60
        self.mouse(w, QEvent.MouseButtonPress, x, y)
        self.mouse(w, QEvent.MouseMove, x + dx, y + dy)
        self.mouse(w, QEvent.MouseButtonRelease, x + dx, y + dy)

    def test_drag_moves_and_is_remembered(self):
        for game in ((5, 192, 1920, 1200), (-1300, 40, 1280, 720)):
            self.path.unlink(missing_ok=True)
            w = WordList(lambda: self.fail("opened settings"), self.typer, self.path)
            w.place(self.view, game)
            before = w.pos()
            self.drag(w, -300, 120)
            self.assertLessEqual(abs(w.x() - before.x() + 300), 1)
            self.assertLessEqual(abs(w.y() - before.y() - 120), 1)
            again = WordList(None, self.typer, self.path)
            again.place(self.view, game)
            self.assertEqual(again.geometry(), w.geometry())

    def test_list_stays_inside_the_game(self):
        w = WordList(None, self.typer, self.path)
        w.place(self.view, (0, 0, 1920, 1200))
        for dx, dy in ((9000, 9000), (-9000, -9000)):
            self.drag(w, dx, dy)
            g = w.geometry()
            self.assertGreaterEqual(min(g.left(), g.top()), 0)
            self.assertLessEqual(g.right(), 1920)
            self.assertLessEqual(g.bottom(), 1200)
        self.path.write_text("broken")
        self.assertEqual(load_position(self.path), START)

    def test_list_keeps_off_the_hidden_word(self):
        g = chest.suggest("." * 7, set(chest.KEYS), CHEST_WORDS)
        w = WordList(None, self.typer, self.path)
        w.place(View(guess=g), (0, 0, 1920, 1080))
        self.assertGreaterEqual(w.y(), 340)
        w.place(self.view, (0, 0, 1920, 1080))
        self.assertEqual(w.y(), START[1])

    def test_bar_stays_put_without_a_board(self):
        opened = []
        w = WordList(lambda: opened.append(1), self.typer, self.path)
        for spot in ((900, 300), (900, 5000)):          # also when dragged to the very bottom
            w.spot = spot
            w.place(self.view, (0, 0, 1920, 1080))
            full = w.geometry()
            w.place(None, (0, 0, 1920, 1080))
            self.assertEqual(w.pos(), full.topLeft())
            self.assertLess(w.height(), 70)
            w.grab()                                    # draws without a board
            self.mouse(w, QEvent.MouseButtonPress, w.x() + w.width() - 20, w.y() + 10)
        self.assertEqual(opened, [1, 1])

    def test_settings_button(self):
        opened = []
        w = WordList(lambda: opened.append(1), self.typer, self.path)
        w.place(self.view, (0, 0, 1920, 1080))
        self.mouse(w, QEvent.MouseButtonPress, w.x() + w.width() - 20, w.y() + 10)
        self.assertEqual(opened, [1])
        self.assertIsNone(w.grip)

    def test_auto_type_switch(self):
        w = WordList(lambda: self.fail("opened settings"), self.typer, self.path)
        w.place(self.view, (0, 0, 1920, 1080))
        self.assertFalse(self.typer.enabled)
        for want in (True, False):
            self.mouse(w, QEvent.MouseButtonPress, w.x() + 200, w.y() + 10)
            self.assertEqual((self.typer.enabled, w.grip), (want, None))

    def test_saved_settings_reach_the_engine(self):
        self.path.write_text(json.dumps({"ends_in_s": 20, "max_length": 4}))
        s = Settings(self.path)
        s.load()
        self.assertEqual((s.boxes["ends_in_s"].value(), s.boxes["max_length"].value()), (20, 4))
        s.boxes["max_length"].setValue(5)
        s.boxes["six_or_more"].setValue(15)
        s.banned.setText("a, e1a")
        s.accept()
        e = Engine(DATA, Calibration(Path(self.dir.name) / "c.json"), self.path)
        e._load_rules()
        self.assertEqual(e.rules, Rules(ends_in_s=20, six_or_more=15, max_length=5,
                                        banned_letters="AE"))

    def test_cancel_and_broken_file(self):
        self.path.write_text("{oops")
        s = Settings(self.path)
        s.load()
        s.boxes["per_t"].setValue(9)
        s.reject()
        self.assertEqual(self.path.read_text(), "{oops")
        s.load()
        self.assertEqual(s.boxes["per_t"].value(), 0)


if __name__ == "__main__":
    unittest.main()
