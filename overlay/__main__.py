"""Letter Quest overlay: run with  python -m overlay"""
import os
import signal
import sys
import threading

os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"      # Qt pixels = screen pixels

import win32gui
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from . import engine, gamedata, window
from .autotype import AutoTyper
from .chest import KEYS
from .vision import COLS, ROWS, content_rect
from .wordlist import GOLD, Settings, WordList, font


class Overlay(QWidget):
    """The numbers on the tiles (clicks go through to the game); also runs the word list."""

    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool |
                         Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.view, self.shown = None, None
        self.status = "wait", "Loading the game's words and tiles"
        self.stop = threading.Event()
        self.hwnd = 0
        self.settings = Settings()
        self.typer = AutoTyper(lambda: self.hwnd)
        self.list = WordList(self._open_settings, self.typer)
        threading.Thread(target=self._work, daemon=True).start()
        timer = QTimer(self)
        timer.timeout.connect(self._tick)
        timer.start(60)

    # --- background thread -------------------------------------------------
    def _work(self):
        print("Waiting for Letter Quest Remastered...", flush=True)
        while not (hwnd := window.find()):
            if self.stop.wait(1):
                return
        self.hwnd = hwnd
        try:
            print("Reading the game's word list and tile art (about 20 s the first time)...",
                  flush=True)
            data = gamedata.load(window.assets_path(hwnd))
        except Exception as e:
            print(f"Couldn't read the game's data: {e}", flush=True)
            self.status = "stop", "Couldn't load the game's data"
            self.view = engine.View(warning=f"Couldn't read the game's data: {e}")
            return
        print("Ready. Close this window to stop the overlay.", flush=True)
        engine.run(self._grab, data, self._publish, self.stop, self.typer)

    def _grab(self):
        if not win32gui.IsWindow(self.hwnd):
            self.hwnd = window.find()
        return window.capture(self.hwnd) if self.hwnd else None

    def _publish(self, view, status):
        self.view, self.status = view, status

    # --- drawing -----------------------------------------------------------
    def _tick(self):
        hwnd = self.hwnd
        rect = window.client_rect(hwnd) if hwnd else None
        view = self.view
        ours = (hwnd, int(self.settings.winId()))
        if not rect or win32gui.GetForegroundWindow() not in ours:
            self.hide()
            if self.list.grip is None:
                self.list.hide()
            return
        self.list.place(view, rect, self.typer.status or self.status)
        if not self.list.isVisible():
            self.list.show()
        if not view:                    # no board: only the bar with the buttons stays
            self.hide()
            return
        if self.geometry().getRect() != rect:
            self.setGeometry(*rect)
        if not self.isVisible():
            self.show()
        if view is not self.shown:
            self.shown = view
            self.update()

    def _open_settings(self):
        rect = window.client_rect(self.hwnd)
        if rect:
            self.settings.open_over(self.hwnd, rect)

    def paintEvent(self, _):
        v = self.view
        if not v or not (v.plays or v.guess):
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x, y, s = content_rect(self.width(), self.height())
        p.translate(x, y)
        p.scale(s, s)
        if v.guess:
            cx, cy = KEYS[v.guess.letter]
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(GOLD, 9))
            p.drawRoundedRect(QRectF(cx - 56, cy - 56, 112, 112), 16, 16)
        else:
            self._draw_order(p, v)

    def _draw_order(self, p, v):
        p.setFont(font(24))
        for n, i in enumerate(v.plays[0].tiles, 1):
            if not v.present[i]:
                continue
            cx, cy = COLS[i % 5], ROWS[i // 5]
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(GOLD, 5))
            p.drawRoundedRect(QRectF(cx - 57, cy - 57, 114, 114), 16, 16)
            p.setPen(QPen(QColor(40, 30, 0), 2))
            p.setBrush(GOLD)
            p.drawEllipse(QPointF(cx - 42, cy - 42), 19, 19)
            p.drawText(QRectF(cx - 61, cy - 61, 38, 38), Qt.AlignCenter, str(n))

    def closeEvent(self, _):
        self.stop.set()


def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    overlay = Overlay()
    code = app.exec()
    overlay.stop.set()
    return code


if __name__ == "__main__":
    sys.exit(main())
