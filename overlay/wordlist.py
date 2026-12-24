"""The draggable word list and the settings window that opens from it."""
import json
import os
from dataclasses import asdict, fields

import win32gui
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QLabel, QLineEdit,
                               QMessageBox, QSpinBox, QVBoxLayout, QWidget)

from .engine import RULES, View
from .gamedata import HOME
from .solver import Rules
from .vision import H, W, content_rect

GOLD, WHITE, GREY = QColor(255, 214, 64), QColor(255, 255, 255), QColor(200, 200, 210)
POSITION = HOME / "position.json"
NOTHING = View()                        # no suggestions: only the bar is shown
WIDTH, BAR, HEADER = 380, 34, 60        # sizes and positions are for the 1920x1080 picture
DOTS = {"ok": QColor(90, 220, 110), "work": QColor(90, 180, 255),       # by kind of status
        "wait": QColor(255, 200, 60), "stop": QColor(255, 95, 85)}
ROOM = HEADER + 10 + 36 * 5 + 48        # space kept free for a normal list under the bar
SLOTS_START, SLOTS_END = 200, 345       # height range of the chest game's hidden word
START = (1520, 170)                     # right side: the buff icons are on the left


def font(size, bold=True):
    f = QFont("Segoe UI")
    f.setPixelSize(size)
    f.setBold(bold)
    return f


def _write(path, data):
    """Replace the file in one go, so the overlay never reads a half-written one."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), "utf-8")
    os.replace(tmp, path)


def load_position(path=POSITION):
    try:
        x, y = json.loads(path.read_text("utf-8"))
        return float(x), float(y)
    except (OSError, ValueError, TypeError):
        return START


class WordList(QWidget):
    def __init__(self, open_settings, typer, path=POSITION):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool |
                         Qt.WindowDoesNotAcceptFocus)       # clicking it leaves the game active
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setCursor(Qt.SizeAllCursor)
        self.setMouseTracking(True)
        self.open_settings, self.typer, self.path = open_settings, typer, path
        self.spot = load_position(path)
        self.status = "wait", ""
        self.view, self.game, self.grip = NOTHING, (0, 0, W, H), None

    def _notes(self):
        v = self.view
        notes = [t for t in (v.modifier, v.warning) if t]
        if v.guess and not v.guess.listed:
            notes.append("Not a known chest word: guessing from the whole dictionary")
        if v.plays and not v.calibrated:
            notes.append("Damage is before your upgrades until you play a word")
        return notes

    def _rows(self):
        """Lines to show, best first: (left text, right text)."""
        v = self.view
        if not v.guess:
            return [(play.word, f"{play.hp_cost}   {n}" if play.hp_cost else f"{n}")
                    for play in v.plays for n in [round(play.damage * v.multiplier)]]
        g = v.guess
        rows = [(f"Click {g.letter}", f"{g.chance:.0%}")]
        rows += [(w.capitalize(), "") for w in g.words[:4]]
        if len(g.words) > 4:
            rows.append((f"+ {len(g.words) - 4} more words fit", ""))
        return rows

    def _height(self):
        lines = 36 * len(self._rows()) + 48 * len(self._notes())
        return HEADER + (10 + lines if lines else 0)

    def _lowest(self):
        """Lowest spot for the bar; the same for any normal list, so the bar holds still."""
        return H - max(self._height(), ROOM)

    def place(self, view, game, status=None):
        """Show this view (or None) at the saved spot of the game window (x, y, width, height)."""
        view = view or NOTHING
        if status and status != self.status:
            self.status = status
            self.update()
        if view is not self.view:
            self.view = view
            self.update()
        self.game = game
        gx, gy, gw, gh = game
        x, y, s = content_rect(gw, gh)
        h = self._height()
        px = min(max(self.spot[0], 0), W - WIDTH)           # always keep it inside the game
        py = min(max(self.spot[1], 0), self._lowest())
        if view.guess and self.grip is None and py < SLOTS_END and py + h > SLOTS_START:
            py = SLOTS_END              # don't cover the hidden word
        rect = (round(gx + x + px * s), round(gy + y + py * s), round(WIDTH * s), round(h * s))
        if self.geometry().getRect() != rect:
            self.setGeometry(*rect)

    # --- mouse -------------------------------------------------------------
    def _gear(self):
        s = self.width() / WIDTH
        return QRectF((WIDTH - 100) * s, 0, 100 * s, BAR * s)

    def _switch(self):
        s = self.width() / WIDTH
        return QRectF(125 * s, 0, 145 * s, BAR * s)

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if self._gear().contains(e.position()):
            self.open_settings()
        elif self._switch().contains(e.position()):
            self.typer.toggle()
            self.update()
        else:
            self.grip = e.globalPosition() - QPointF(self.pos())

    def mouseMoveEvent(self, e):
        if self.grip is None:
            over = any(b.contains(e.position()) for b in (self._gear(), self._switch()))
            self.setCursor(Qt.PointingHandCursor if over else Qt.SizeAllCursor)
            return
        gx, gy, gw, gh = self.game
        x, y, s = content_rect(gw, gh)
        to = e.globalPosition() - self.grip
        self.spot = (min(max((to.x() - gx - x) / s, 0), W - WIDTH),
                     min(max((to.y() - gy - y) / s, 0), self._lowest()))
        self.place(self.view, self.game)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.grip is not None:
            self.grip = None
            _write(self.path, self.spot)

    # --- drawing -----------------------------------------------------------
    def paintEvent(self, _):
        v = self.view
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(self.width() / WIDTH, self.width() / WIDTH)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(10, 8, 20, 205))
        p.drawRoundedRect(QRectF(0, 0, WIDTH, self._height()), 12, 12)
        p.setFont(font(15, False))
        p.setPen(GREY)
        head = QRectF(14, 0, WIDTH - 28, BAR)
        p.drawText(head, Qt.AlignVCenter | Qt.AlignLeft, "Drag to move")
        p.drawText(head, Qt.AlignVCenter | Qt.AlignRight, "\u2699 Settings")
        on = self.typer.enabled
        p.setPen(GOLD if on else GREY)
        p.drawText(QRectF(125, 0, 145, BAR), Qt.AlignCenter,
                   "Auto mode: ON" if on else "Auto mode: off")
        kind, text = self.status
        p.setPen(Qt.NoPen)
        p.setBrush(DOTS[kind])
        p.drawEllipse(QRectF(16, BAR + 6, 10, 10))
        p.setPen(WHITE)
        p.setFont(font(14, False))
        p.drawText(QRectF(34, BAR, WIDTH - 48, 22), Qt.AlignVCenter | Qt.AlignLeft, text)
        top = HEADER
        for i, (left, right) in enumerate(self._rows()):
            row = QRectF(14, top, WIDTH - 28, 36)
            p.setFont(font(27 if i == 0 else 21))
            p.setPen(GOLD if i == 0 else WHITE)
            p.drawText(row, Qt.AlignVCenter | Qt.AlignLeft, left)
            p.drawText(row, Qt.AlignVCenter | Qt.AlignRight, right)
            top += 36
        p.setFont(font(16, False))
        p.setPen(GREY)
        for note in self._notes():
            p.drawText(QRectF(14, top, WIDTH - 28, 46), Qt.AlignVCenter | Qt.TextWordWrap, note)
            top += 48


class Settings(QDialog):
    """Edits rules.json; the overlay picks up the new values by itself."""
    BOOKS = (("double_letters", "Duality (double letters)"),
             ("ends_in_s", "Plurality (ends in S)"),
             ("contains_qua", "Quality (contains QUA)"),
             ("palindrome", "Reversal (palindromes)"),
             ("six_or_more", "Hexadic Hitting (6+ letters)"),
             ("per_t", "Tee Time (each T)"),
             ("crystal_boost", "Precious Power (crystals)"))
    LIMITS = (("min_length", "Shortest word that does damage"),
              ("max_length", "Longest word that does damage"))

    def __init__(self, path=RULES):
        super().__init__(None, Qt.WindowStaysOnTopHint | Qt.WindowCloseButtonHint)
        self.setWindowTitle("Letter Quest overlay settings")
        self.setFont(font(16, False))
        self.path, self.boxes = path, {}
        books, limits = QGroupBox("Equipped books"), QGroupBox("Stage limits")
        form = QFormLayout(books)
        form.addRow(QLabel("Enter the bonus shown in the game, or leave it Off."))
        for key, label in self.BOOKS:
            form.addRow(label, self._number(key, 500, "%"))
        form = QFormLayout(limits)
        for key, label in self.LIMITS:
            form.addRow(label, self._number(key, 15, " letters"))
        self.banned = QLineEdit()
        self.banned.setPlaceholderText("None")
        self.banned.setMaxLength(26)
        form.addRow("Banned letters", self.banned)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        for w in (books, limits, buttons):
            layout.addWidget(w)

    def _number(self, key, top, suffix):
        box = self.boxes[key] = QSpinBox()
        box.setRange(0, top)
        box.setSuffix(suffix)
        box.setSpecialValueText("Off")
        return box

    def load(self):
        rules = asdict(Rules())
        try:
            raw = json.loads(self.path.read_text("utf-8"))
            rules.update({k: v for k, v in raw.items() if k in rules})
        except (OSError, ValueError, AttributeError):
            pass
        for key, box in self.boxes.items():
            try:
                box.setValue(round(float(rules[key])))
            except (TypeError, ValueError):
                box.setValue(0)
        self.banned.setText(str(rules["banned_letters"]).upper())

    def accept(self):
        values = {k: b.value() for k, b in self.boxes.items()}
        letters = [c for c in self.banned.text().upper() if "A" <= c <= "Z"]
        values["banned_letters"] = "".join(dict.fromkeys(letters))
        if 0 < values["max_length"] < values["min_length"]:
            QMessageBox.warning(self, self.windowTitle(),
                                "The shortest word can't be longer than the longest word.")
            return
        try:
            _write(self.path, {f.name: values[f.name] for f in fields(Rules)})
        except OSError as e:
            QMessageBox.warning(self, self.windowTitle(), f"Couldn't save the settings: {e}")
            return
        super().accept()

    def open_over(self, game_window, rect):
        """Show in the middle of the game; hand the game its focus back afterwards."""
        self.game_window = game_window
        if not self.isVisible():
            self.load()
            self.adjustSize()
            x, y, w, h = rect
            self.move(x + (w - self.width()) // 2, y + (h - self.height()) // 2)
        self.show()
        self.raise_()
        self.activateWindow()

    def done(self, result):
        super().done(result)
        hwnd = getattr(self, "game_window", 0)
        if hwnd and win32gui.IsWindow(hwnd):
            try:
                win32gui.SetForegroundWindow(hwnd)
            except win32gui.error:
                pass                    # Windows refused: the user clicks the game instead
