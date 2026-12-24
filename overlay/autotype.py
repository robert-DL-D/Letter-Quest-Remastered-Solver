"""Auto mode: types the suggested word into the game and attacks with it."""
import ctypes
import time
from ctypes import wintypes

import win32api
import win32gui

KEY_GAP = .06           # seconds between letters
RETRY_AFTER = 1.5       # if the game ignored the keys completely, try again
RETRY_SLOW = 4          # ...and keep trying, but less often
ATTACK = "\r"           # Enter, the game's default attack key
_HELD = (0x10, 0x11, 0x12, 0x5B, 0x5C)      # shift, ctrl, alt, windows keys


class _Key(ctypes.Structure):
    _fields_ = [("vk", wintypes.WORD), ("scan", wintypes.WORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Mouse(ctypes.Structure):             # only here to give the union its real size
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Union(ctypes.Union):
    _fields_ = [("key", _Key), ("mouse", _Mouse)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _Union)]


def press(key):
    vk = ord(key)                           # A-Z and Enter are their own key codes
    hold = .12 if key == ATTACK else .02    # the game only notices Enter if held for a frame
    scan = win32api.MapVirtualKey(vk, 0)
    for flags in (0, 2):                    # down, up
        event = _Input(1, _Union(key=_Key(vk, scan, flags, 0, 0)))
        ctypes.windll.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_Input))
        time.sleep(hold if flags == 0 else .02)


def modifier_held():
    return any(win32api.GetAsyncKeyState(k) & 0x8000 for k in _HELD)


class AutoTyper:
    """Plays each word (or chest letter) once, only while the game is the active window."""

    def __init__(self, game_window, press=press, foreground=win32gui.GetForegroundWindow,
                 held=modifier_held, clock=time.time, sleep=time.sleep):
        self.enabled = False                # always starts switched off
        self.game_window = game_window      # function returning the game's window handle
        self.press, self.foreground, self.held = press, foreground, held
        self.clock, self.sleep = clock, sleep
        self.done, self.typed_at, self.tries = None, 0, 0
        self.word, self.attacks = None, 0   # the word typed on this board, attack presses
        self.yours = False                  # you picked letters on this board: hands off
        self.closed_at = -RETRY_AFTER
        self.status = None                  # (kind, text) for the status line, None = nothing

    def toggle(self):
        self.enabled = not self.enabled
        self.done = self.word = self.status = None
        self.yours = False

    def _too_soon(self, tries):
        return self.clock() - self.typed_at < (RETRY_AFTER if tries < 2 else RETRY_SLOW)

    def _allowed(self):
        hwnd = self.game_window()
        return self.enabled and hwnd and self.foreground() == hwnd and not self.held()

    def _attack(self, view):
        """Attack once exactly the typed word is on the board; never with your own letters."""
        picked = sorted(t.letter for t, there in zip(view.board, view.present) if not there)
        if not self.word or view.board != self.done or picked != sorted(self.word):
            if self.word and self.clock() - self.typed_at < RETRY_AFTER:
                return                      # the letters are still flying to their place
            self.status = "stop", "Paused: other letters picked. Attack or clear them"
            return
        if self.attacks and self._too_soon(self.attacks):
            return
        if self._allowed():
            self.status = ("work", "Attacking") if self.attacks < 2 else \
                ("wait", "The game isn't reacting, trying again")
            self.attacks += 1
            self.press(ATTACK)
            self.typed_at = self.clock()

    def _close_callout(self):
        """Close the boss info box: the game ignores letters while it is open."""
        self.status = "work", "Closing the enemy info"
        self.done = self.word = None        # type the word afresh once it's gone
        if self.clock() - self.closed_at >= RETRY_AFTER:
            self.closed_at = self.clock()
            self.press(ATTACK)

    def offer(self, view, callout=False):
        """Called with every new view; types if there is something new and settled to type."""
        if not self.enabled:
            self.status = None
            return
        if not self._allowed():
            if self.held():
                self.status = "stop", "Paused: Shift, Ctrl, Alt or Win is held down"
            else:                           # only visible while our own settings are open
                self.status = "stop", "Paused while the settings are open"
            return
        if callout and not (view and view.plays and not all(view.present)):
            self._close_callout()
            return
        if view is None:
            self.status = None
            return
        if view.plays and not all(view.present):
            self.yours = True               # not typed again if you clear the word
            self._attack(view)
            return
        if not view.ready:
            self.status = None
            return
        if view.guess:
            what, letters = (view.guess.pattern, view.guess.left), view.guess.letter
        elif view.plays and view.plays[0].damage > 0:
            what, letters = view.board, view.plays[0].word
        else:
            self.status = None if not view.board else (
                "stop", "Paused: no word does damage. Swap the letters")
            return
        if what == self.done:
            if self.yours:
                self.status = "stop", "Paused: word cleared. Switch Auto mode off and on"
                return
            if self._too_soon(self.tries):
                return
        else:
            self.tries, self.yours = 0, False
        self.done, self.tries = what, self.tries + 1
        self.status = ("work", f"Typing {letters}") if self.tries < 3 else \
            ("wait", "The game isn't reacting, trying again")
        self.word, self.attacks = None if view.guess else letters, 0
        for c in letters:
            if not self._allowed():         # you switched window or turned it off: stop at once
                break
            self.press(c)
            self.sleep(KEY_GAP)
        self.typed_at = self.clock()
