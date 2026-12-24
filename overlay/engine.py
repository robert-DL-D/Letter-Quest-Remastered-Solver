"""Watches the game window and keeps the current suggestions up to date."""
import json
import statistics
import time
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np

from . import panel
from .chest import ChestReader, suggest
from .gamedata import HOME, chest_words
from .solver import Modifier, Rules, Solver
from .vision import BoardReader, callout_showing, normalise

STATE = HOME / "calibration.json"
RULES = Path(__file__).resolve().parent.parent / "rules.json"


@dataclass
class View:
    """What the overlay should draw."""
    plays: list = field(default_factory=list)
    present: list = field(default_factory=list)     # which of the 15 tiles are still on the board
    multiplier: float = 1.0
    calibrated: bool = False
    modifier: str = ""
    warning: str = ""
    guess: object = None                            # set during the treasure chest game
    board: tuple = ()
    ready: bool = False                             # everything on screen has been read


class Calibration:
    """Learns your overall damage multiplier (Damage Up etc.) from the damage the game reports."""

    def __init__(self, path=STATE):
        self.path = path
        try:
            self.samples = [float(x) for x in json.loads(path.read_text())][-5:]
        except (OSError, ValueError, TypeError):
            self.samples = []

    @property
    def multiplier(self):
        return statistics.median(self.samples) if self.samples else 1.0

    def add(self, predicted, actual):
        if predicted > 0 and .5 <= actual / predicted <= 20:
            self.samples = (self.samples + [actual / predicted])[-5:]
            self.path.parent.mkdir(exist_ok=True)
            self.path.write_text(json.dumps(self.samples))


class Engine:
    def __init__(self, data, calibration=None, rules_path=RULES, ocr=panel.read_lines):
        self.reader = BoardReader(data["art"])
        self.solver = Solver(data["words"])
        self.chest = ChestReader(data["art"])
        self.chest_words = chest_words(data["text"])
        self.chest_seen, self.chest_view, self.chest_misses = None, None, 0
        self.parser = panel.ModifierParser(data["text"])
        self.calibration = calibration or Calibration()
        self.rules_path, self.ocr = rules_path, ocr
        self.rules, self.rules_stamp, self.rules_error = Rules(), None, ""
        self.modifier, self.warning = Modifier(), ""
        self.gem_name = data["text"].get("GemPileName", "Pile of Gems").lower()
        self.gems, self.enemy_known, self.settled = False, False, 0
        self.callout = False            # the enemy info box is open
        self.status = "wait", "Looking for the letters"
        self.board_at = self.odd_since = None
        self.typing = False             # words will be typed, so the game picks the tiles
        self.board = self.candidate = None
        self.tiles = [None] * 15
        self.plays, self.solved_for = [], None
        self.history = []               # (board, modifier) of the last boards, newest last
        self.recent = None
        self.seen = {}

    def _load_rules(self):
        try:
            stamp = self.rules_path.stat().st_mtime
        except OSError:
            return
        if stamp == self.rules_stamp:
            return
        self.rules_stamp = stamp
        try:
            raw = json.loads(self.rules_path.read_text("utf-8"))
            names = {f.name for f in fields(Rules)}
            self.rules = Rules(**{k: v for k, v in raw.items() if k in names})
            self.rules_error = ""
        except (ValueError, TypeError) as e:
            self.rules_error = f"rules.json: {e}"

    def _changed(self, name, image):
        """True once a text box has changed and then held still for one look."""
        thumb = image[::3, ::3].astype(np.int16)
        last, done = self.seen.get(name, (None, None))
        self.seen[name] = (thumb, done)
        if last is None or np.abs(thumb - last).max() > 60:
            return False
        if done is not None and np.abs(thumb - done).max() <= 60:
            return False
        self.seen[name] = (thumb, thumb)
        return True

    def _read_text(self, view):
        box = panel.crop(view, panel.ENEMY_BOX)
        if self._changed("enemy", box):
            lines = self.ocr(box)
            self.gems = any(panel.misread(self.gem_name, x.lower()) <= 1.5 for x in lines[:2])
            self.enemy_known = bool(lines)
            self.modifier, self.warning = (Modifier(), "") if self.gems else \
                self.parser.parse(lines)
            if self.warning:            # a larger picture is sometimes read better
                again = self.ocr(cv2.resize(box, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
                self.modifier, self.warning = self.parser.parse(again)
        now, done = self.seen["enemy"]
        same = done is not None and np.abs(now - done).max() <= 60
        self.settled = self.settled + 1 if same and self.enemy_known else 0
        box = panel.crop(view, panel.RECENT_BOX)
        if self._changed("recent", box):
            words = panel.parse_recent(self.ocr(box))
            if self.recent is not None and words and words != self.recent:
                self._learn(*words[0])
            self.recent = words

    def _learn(self, word, damage):
        for board, modifier in reversed(self.history):
            predicted = self.solver.score(word, board, self.rules, modifier)
            if predicted is not None:
                self.calibration.add(predicted, damage)
                return

    def _chest(self, view):
        """Suggestion for the treasure chest game, or None if it isn't on screen."""
        seen = self.chest.read(view, self.reader.skin)
        steady, self.chest_seen = seen is not None and seen == self.chest_seen, seen
        if steady:
            self.chest_misses = 0
            guess = suggest(*seen, self.chest_words, self.solver.words)
            if self.chest_view is None or guess != self.chest_view.guess:
                self.chest_view = View(guess=guess, ready=True) if guess else \
                    View(warning="No word I know fits this chest")
        elif seen is None:
            self.chest_misses += 1      # tiles are flipping, or the game is over
            if self.chest_misses > 4:
                self.chest_view = None
        return self.chest_view

    def step(self, frame):
        """Feed one picture of the game; returns a View, or None when there is no board."""
        result = self._step(frame)
        self.status = self._describe(result)
        return result

    def _describe(self, result):
        """What is going on, as (kind, text). Kinds: ok, wait, stop."""
        now, unread = time.time(), self.tiles.count(None)
        if result or not 0 < unread < 8:
            self.odd_since = None
        elif self.odd_since is None:
            self.odd_since = now
        if result and result.board:
            self.board_at = now
        if self.callout:
            return "stop", "Enemy info is open: the game is waiting for you"
        if result and result.guess:
            return "ok", "Treasure chest: pick a letter"
        if result and result.board:
            if not result.plays:
                return "stop", "No word fits. Swap the letters"
            return ("ok", "Ready") if result.ready or not all(result.present) else \
                ("wait", "Reading the enemy")
        if result:
            return "stop", "Chest word not recognized"
        if self.odd_since and now - self.odd_since > 2:
            return "stop", f"Can't read {unread} of the 15 tiles"
        if all(self.tiles) or self.odd_since:
            return "wait", "Reading the letters"
        if self.board_at and now - self.board_at < 15:
            return "wait", "Waiting for your turn"
        return "wait", "No letters on screen"

    def _step(self, frame):
        view = normalise(frame)
        self.tiles = tiles = self.reader.read(view)
        self.callout = any(tiles) and callout_showing(view)
        self._load_rules()
        if all(tiles):
            if tiles == self.candidate and tiles != self.board:     # same twice: not mid-animation
                self.board = tiles
            self.candidate = tiles
        elif self.board and any(tiles) and \
                all(t is None or t == b for t, b in zip(tiles, self.board)):
            pass                        # letters are being picked: keep the suggestion
        else:
            self.board = None
        if any(tiles):
            self._read_text(view)
        if not self.board:
            return None if any(tiles) else self._chest(view)
        self.chest_view = None
        key = (tuple(self.board), repr(self.modifier), repr(self.rules), self.gems,
               self.typing)
        if key != self.solved_for:
            self.solved_for = key
            # stage length limits don't apply to the gem pile
            rules = replace(self.rules, min_length=0, max_length=0) if self.gems else self.rules
            self.plays = self.solver.best(self.board, rules, self.modifier, gems=self.gems,
                                          typed=self.typing)
            self.history = [h for h in self.history if h[0] != self.board][-2:]
            self.history.append((self.board, self.modifier))
        return View(self.plays, [t is not None for t in tiles], self.calibration.multiplier,
                    bool(self.calibration.samples), self.modifier.text,
                    self.rules_error or self.warning,
                    board=tuple(self.board), ready=self.settled >= 3 and tiles == self.board)


def run(grab, data, publish, stop, typer, interval=.2):
    """Background loop. grab() -> picture or None; publish(View or None, (kind, status))."""
    engine = Engine(data)
    while not stop.is_set():
        started = time.time()
        try:
            frame = grab()
            engine.typing = typer.enabled
            view = engine.step(frame) if frame is not None else None
            publish(view, engine.status if frame is not None else
                    ("wait", "Waiting for the game"))
            typer.offer(view, engine.callout and frame is not None)
            # look less often outside battles
            pause = interval if view or engine.chest_seen else interval * 3
        except Exception as e:          # keep running; show what went wrong
            publish(View(warning=f"{type(e).__name__}: {e}"), ("stop", "Error, trying again"))
            pause = 1
        stop.wait(max(.05, pause - (time.time() - started)))
