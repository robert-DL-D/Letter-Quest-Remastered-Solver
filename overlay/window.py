"""Finds and photographs the game window (works even if something covers it)."""
import ctypes
from pathlib import Path

import numpy as np
import win32api
import win32con
import win32gui
import win32process
import win32ui

TITLE = "Letter Quest Remastered"
_PRINT_CLIENT_FULL = 3


def find():
    return win32gui.FindWindow(None, TITLE)


def assets_path(hwnd):
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    h = win32api.OpenProcess(win32con.PROCESS_QUERY_INFORMATION | win32con.PROCESS_VM_READ, 0, pid)
    try:
        exe = Path(win32process.GetModuleFileNameEx(h, 0))
    finally:
        win32api.CloseHandle(h)
    return exe.with_name(exe.stem + "_Data") / "resources.assets"


def client_rect(hwnd):
    """x, y, width, height on screen, or None if there is nothing to see."""
    if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
        return None
    _, _, w, h = win32gui.GetClientRect(hwnd)
    if w < 200 or h < 150:
        return None
    return (*win32gui.ClientToScreen(hwnd, (0, 0)), w, h)


def capture(hwnd):
    rect = client_rect(hwnd)
    if not rect:
        return None
    w, h = rect[2:]
    dc = win32gui.GetDC(hwnd)
    src = win32ui.CreateDCFromHandle(dc)
    mem = src.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    try:
        bmp.CreateCompatibleBitmap(src, w, h)
        mem.SelectObject(bmp)
        if not ctypes.windll.user32.PrintWindow(hwnd, mem.GetSafeHdc(), _PRINT_CLIENT_FULL):
            return None
        raw = np.frombuffer(bmp.GetBitmapBits(True), np.uint8)
        return raw.reshape(h, w, 4)[:, :, :3].copy()
    finally:
        mem.DeleteDC()
        src.DeleteDC()
        win32gui.DeleteObject(bmp.GetHandle())
        win32gui.ReleaseDC(hwnd, dc)
