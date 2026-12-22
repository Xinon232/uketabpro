"""File and folder pickers that can show or leave out hidden files.

Linux: Tk's own dialog, which has a switch for this. Windows: the system dialog follows Explorer's setting; to show
hidden files anyway it is opened directly (IFileOpenDialog), which has an option for it. macOS: the system dialog
has no such option for Tk, the user presses Cmd+Shift+. in it."""

from __future__ import annotations

import platform
import queue
import threading
from pathlib import Path
from typing import List, Optional, Tuple

FileTypes = List[Tuple[str, str]]


def can_switch_hidden() -> bool:
    return platform.system() != "Darwin"


def hidden_hint() -> str:
    return {"Darwin": "in the file window, press Cmd+Shift+. instead",
            "Windows": "off: as set in Windows Explorer"}.get(platform.system(), "names that start with a dot")


# Tk only finds hidden folders, not hidden files, while a file type is chosen, and "*.mp3" misses "SONG.MP3" on
# Linux. This adds the missing patterns and then calls Tk's own procedure.
_TK_GLOB = """
if {[info commands ::tk::dialog::file::GlobFilteredTk] eq ""} {
    rename ::tk::dialog::file::GlobFiltered ::tk::dialog::file::GlobFilteredTk
    proc ::tk::dialog::file::GlobFiltered {dir type {overrideFilter 0}} {
        variable showHiddenVar
        upvar 1 data(filter) filter
        set data(filter) $filter
        if {!$overrideFilter && $filter ne "*"} {
            set all {}
            foreach p $filter {
                lappend all $p [string toupper $p]
                if {$showHiddenVar} { lappend all .$p .[string toupper $p] }
            }
            set data(filter) [lsort -unique $all]
        }
        return [lsort -unique [GlobFilteredTk $dir $type $overrideFilter]]
    }
}
"""


def _tk_hidden(root, show: bool) -> bool:
    """Set the switch of Tk's own dialog (X11); False when this Tk uses a system dialog."""
    if root.tk.call("tk", "windowingsystem") != "x11":
        return False
    try:
        root.tk.call("tk_getOpenFile", "-nosuchoption")      # loads the dialog's code (always an error)
    except Exception:
        pass
    try:
        root.tk.call("set", "::tk::dialog::file::showHiddenBtn", 1)
        root.tk.call("set", "::tk::dialog::file::showHiddenVar", int(show))
    except Exception:
        return False
    try:
        root.tk.eval(_TK_GLOB)
    except Exception:
        pass                                                 # another Tk version: its own listing is used
    return True


def pick(root, title: str, show_hidden: bool, folder: bool = False, filetypes: Optional[FileTypes] = None,
         start: str = "") -> Tuple[str, bool]:
    """Ask for a file (or folder). Returns (path or "", show_hidden): on Linux the switch can also be changed
    inside the dialog, so the choice comes back."""
    from tkinter import filedialog

    if not (start and Path(start).is_dir()):
        start = ""
    if platform.system() == "Windows" and show_hidden:
        try:
            return _windows_pick(root, title, folder, filetypes, start), True
        except Exception:
            pass                                             # the normal dialog still works
    switchable = _tk_hidden(root, show_hidden)
    kw = {"title": title, "parent": root}
    if start:
        kw["initialdir"] = start
    if folder:
        p = filedialog.askdirectory(**kw)
    else:
        p = filedialog.askopenfilename(filetypes=filetypes or [], **kw)
    if switchable:
        show_hidden = bool(int(root.tk.call("set", "::tk::dialog::file::showHiddenVar")))
    return (str(p) if p else ""), show_hidden


# ---------------------------------------------------------------------- Windows
def _windows_pick(root, title, folder, filetypes, start) -> str:
    """The system dialog in its own thread: its message loop must not run Tk's callbacks. The window keeps
    drawing meanwhile and is blocked by the dialog like by any other."""
    import ctypes

    owner = ctypes.windll.user32.GetAncestor(ctypes.c_void_p(root.winfo_id()), 2)
    answer: "queue.Queue[tuple]" = queue.Queue()

    def work():
        try:
            answer.put((True, windows_dialog(title, folder, filetypes, start, owner)))
        except Exception as exc:  # noqa: BLE001 - handed to the caller
            answer.put((False, exc))

    threading.Thread(target=work, daemon=True).start()
    import tkinter as tk

    flag = tk.BooleanVar(root, False)

    def look():
        if answer.empty():
            root.after(50, look)
        else:
            flag.set(True)

    look()
    if not flag.get():
        root.wait_variable(flag)
    ok, val = answer.get()
    if not ok:
        raise val
    return val


def windows_dialog(title: str, folder: bool = False, filetypes: Optional[FileTypes] = None, start: str = "",
                   owner=None) -> str:
    """IFileOpenDialog with "always show hidden files". Returns "" when cancelled."""
    import ctypes
    import uuid
    from ctypes import POINTER, byref, c_long, c_uint, c_ulong, c_void_p, c_wchar_p

    ole32, shell32 = ctypes.WinDLL("ole32"), ctypes.WinDLL("shell32")

    def guid(text):
        return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)

    def call(obj, index, types, *args) -> int:
        table = ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0]
        return ctypes.WINFUNCTYPE(c_long, c_void_p, *types)(table[index])(obj, *args)

    def check(hr):
        if hr < 0:
            raise OSError(f"file dialog failed (0x{hr & 0xFFFFFFFF:08X})")

    class Filter(ctypes.Structure):
        _fields_ = [("name", c_wchar_p), ("spec", c_wchar_p)]

    RELEASE, SHOW, SET_TYPES, SET_OPTIONS, GET_OPTIONS, SET_FOLDER, SET_TITLE, GET_RESULT = 2, 3, 4, 9, 10, 12, 17, 20
    PICK_FOLDERS, FILE_SYSTEM, MUST_EXIST, SHOW_HIDDEN = 0x20, 0x40, 0x1000, 0x10000000
    CANCELLED = 0x800704C7
    ole32.CoCreateInstance.argtypes = [c_void_p, c_void_p, c_ulong, c_void_p, c_void_p]
    ole32.CoCreateInstance.restype = c_long
    shell32.SHCreateItemFromParsingName.argtypes = [c_wchar_p, c_void_p, c_void_p, c_void_p]
    shell32.SHCreateItemFromParsingName.restype = c_long
    ole32.CoTaskMemFree.argtypes = [c_void_p]
    started = ole32.CoInitializeEx(None, 2) >= 0
    dlg = c_void_p()
    try:
        check(ole32.CoCreateInstance(guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"), None, 1,
                                     guid("D57C7288-D4AD-4768-BE02-9D969532D960"), byref(dlg)))
        opts = c_ulong()
        check(call(dlg, GET_OPTIONS, [c_void_p], byref(opts)))
        flags = opts.value | FILE_SYSTEM | SHOW_HIDDEN | (PICK_FOLDERS if folder else MUST_EXIST)
        check(call(dlg, SET_OPTIONS, [c_ulong], flags))
        check(call(dlg, SET_TITLE, [c_wchar_p], title))
        if filetypes and not folder:
            rows = (Filter * len(filetypes))(*[Filter(n, ";".join(s.split())) for n, s in filetypes])
            check(call(dlg, SET_TYPES, [c_uint, c_void_p], len(filetypes), rows))
        if start:
            item = c_void_p()
            if shell32.SHCreateItemFromParsingName(str(Path(start)), None,
                                                   guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), byref(item)) >= 0:
                call(dlg, SET_FOLDER, [c_void_p], item)
                call(item, RELEASE, [])
        hr = call(dlg, SHOW, [c_void_p], owner)
        if hr & 0xFFFFFFFF == CANCELLED:
            return ""
        check(hr)
        item, text = c_void_p(), c_void_p()
        check(call(dlg, GET_RESULT, [c_void_p], byref(item)))
        try:
            check(call(item, 5, [c_ulong, c_void_p], 0x80058000, byref(text)))   # its path in the file system
            return ctypes.wstring_at(text.value)
        finally:
            ole32.CoTaskMemFree(text)
            call(item, RELEASE, [])
    finally:
        if dlg:
            call(dlg, RELEASE, [])
        if started:
            ole32.CoUninitialize()
