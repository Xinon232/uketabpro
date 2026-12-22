"""The window itself: every button is really pressed (needs tkinter and a screen; on Linux e.g. xvfb-run)."""

import platform
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

tk = pytest.importorskip("tkinter")

from uketabpro import config, filedialogs, gui, pipeline  # noqa: E402
from uketabpro.config import Settings, load_settings  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "cfg" / "settings.json")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no screen: {exc}")
    errors = []
    root.report_callback_exception = lambda *e: errors.append(e)
    a = gui.App(root)
    a.out.set(str(tmp_path / "tabs"))
    root.update()
    yield a
    if a.root is not None:
        root.destroy()
    assert not errors, errors


def _wait(app, until, seconds=10):
    end = time.time() + seconds
    while not until() and time.time() < end:
        app.root.update()
        time.sleep(0.01)
    assert until()


def _widgets(w):
    yield w
    for c in w.winfo_children():
        yield from _widgets(c)


def _button(parent, text):
    return next(w for w in _widgets(parent) if w.winfo_class() in ("TButton", "Button", "TCheckbutton")
                and str(w.cget("text")) == text)


def test_make_runs_with_the_chosen_options(app, monkeypatch, tmp_path):
    seen = {}

    def fake(src, out, opts, log, progress):
        seen.update(src=src, out=out, opts=opts)
        log("working")
        progress(0.5)
        return SimpleNamespace(files={"txt": tmp_path / "x.txt"}, warnings=[])

    monkeypatch.setattr(pipeline, "transcribe", fake)
    app.src.set("song.mp3")
    app.mode.set("arrange")
    app.inst.set("ukulele-lowg")
    app.difficulty.set("Advanced")
    app._mode_changed()
    app.go.invoke()
    _wait(app, lambda: app.result is not None)
    assert seen["src"] == "song.mp3" and seen["out"] == tmp_path / "tabs"
    o = seen["opts"]
    assert (o.mode, o.instrument, o.extras.difficulty) == ("arrange", "ukulele-lowg", "advanced")
    assert str(app.go.cget("text")) == "Make arrangement" and str(app.open_btn.cget("state")) == "normal"
    s = load_settings()
    assert s.instrument == "ukulele-lowg" and s.difficulty == "advanced"


def test_settings_window_saves_and_resets(app):
    app.open_settings()
    app.root.update()
    if filedialogs.can_switch_hidden():
        _button(app._dlg, "Show hidden files when browsing").invoke()
    else:
        app.hidden.set(True)
    _button(app._dlg, "Fills between phrases")                       # all tabs exist
    app.extras["fills"].set(False)
    app.beats.set("3")
    _button(app._dlg, "Close").invoke()
    assert app._dlg is None
    s = load_settings()
    assert s.show_hidden and not s.fills and s.beats_per_bar == 3
    app.open_settings()
    _button(app._dlg, "Reset to defaults").invoke()
    _button(app._dlg, "Close").invoke()
    s, d = load_settings(), Settings()
    assert (s.show_hidden, s.fills, s.beats_per_bar) == (d.show_hidden, d.fills, d.beats_per_bar) == (False, True, 0)


def test_cancel_stops_the_job(app, monkeypatch):
    started, go_on = threading.Event(), threading.Event()

    def slow(src, out, opts, log, progress):
        log("step 1")
        started.set()
        go_on.wait(10)
        try:
            log("step 2")
        except Exception:                                             # a fallback in the job must not catch it
            pass
        raise AssertionError("not cancelled")

    monkeypatch.setattr(pipeline, "transcribe", slow)
    app.src.set("song.mp3")
    app.go.invoke()
    _wait(app, started.is_set)
    assert str(app.go.cget("text")) == "Cancel"
    app.mode.set("arrange")
    app._mode_changed()                                               # does not take the Cancel button away
    assert str(app.go.cget("text")) == "Cancel"
    app.go.invoke()
    go_on.set()
    _wait(app, lambda: not app.running)
    assert "Cancelled." in app.log.get("1.0", "end") and app.result is None
    assert str(app.go.cget("text")) == "Make arrangement" and str(app.go.cget("state")) == "normal"


def test_browse_remembers_folder_and_hidden_choice(app, monkeypatch, tmp_path):
    song = tmp_path / "music" / "a.mp3"
    song.parent.mkdir()
    song.touch()
    asked = []

    def fake(root, title, hidden, **kw):
        asked.append((hidden, kw.get("start")))
        return str(song), True                                        # switched on inside the dialog

    monkeypatch.setattr(gui, "pick", fake)
    app.browse_src()
    app.browse_src()
    assert app.src.get() == str(song)
    assert asked == [(False, ""), (True, str(song.parent))]
    assert load_settings().show_hidden


def test_closing_the_window_keeps_the_choices(app):
    app.inst.set("ukulele-lowg")
    app.close()
    app.root = None
    assert load_settings().instrument == "ukulele-lowg"


def test_window_fits_small_screens(app):
    app.root.update()
    assert app.root.winfo_reqheight() <= 680                          # 1366 x 768 with the taskbar
    app.open_settings()
    app.root.update()
    assert app._dlg.winfo_reqheight() <= 680


@pytest.mark.skipif(platform.system() != "Linux", reason="Tk's own dialog is only used on Linux")
@pytest.mark.parametrize("show", [False, True])
def test_linux_dialog_lists_hidden_files_only_when_wanted(app, tmp_path, show):
    d = tmp_path / "files"
    d.mkdir()
    for n in ("song.mp3", "LOUD.MP3", ".secret.mp3", "notes.doc"):
        (d / n).touch()
    names = []

    def look():
        icons = [w for w in app.root.tk.splitlist(app.root.tk.call("info", "commands", ".__tk_filedialog.contents.icons*"))]
        canvas = next(w for w in icons if str(w).endswith(".canvas"))
        for item in app.root.tk.splitlist(app.root.tk.call(canvas, "find", "all")):
            if app.root.tk.call(canvas, "type", item) == "text":
                names.append(str(app.root.tk.call(canvas, "itemcget", item, "-text")))
        app.root.tk.call("destroy", ".__tk_filedialog")

    app.root.after(700, look)
    p, hidden = filedialogs.pick(app.root, "Pick", show, filetypes=gui.MEDIA_TYPES, start=str(d))
    assert p == "" and hidden is show
    assert sorted(names) == sorted(["song.mp3", "LOUD.MP3"] + ([".secret.mp3"] if show else []))


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows dialog")
@pytest.mark.parametrize("folder", [False, True])
def test_windows_dialog_opens_and_cancels(app, tmp_path, folder):
    import ctypes

    title = f"UkeTabPro test {folder}"
    found = []

    def close():
        for _ in range(200):
            h = ctypes.windll.user32.FindWindowW(None, title)
            if h:
                found.append(h)
                time.sleep(0.5)
                ctypes.windll.user32.PostMessageW(h, 0x0111, 2, 0)    # the Cancel button
                return
            time.sleep(0.05)

    threading.Thread(target=close, daemon=True).start()
    p = filedialogs._windows_pick(app.root, title, folder, gui.MEDIA_TYPES, str(tmp_path))
    assert found and p == ""
