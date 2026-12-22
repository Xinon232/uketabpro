"""Desktop window (tkinter, ships with Python on Windows; on Linux install the python3-tk package)."""

from __future__ import annotations

import os
import platform
import queue
import subprocess
import threading
import traceback
from pathlib import Path

from . import __version__
from .config import load_settings, save_settings
from .filedialogs import can_switch_hidden, hidden_hint, pick
from .model import DIFFICULTIES, EXTRAS, INSTRUMENTS

# (settings field, label, tooltip-style explanation shown next to it)
FEATURES = [
    ("find_repeats", "Use repeat signs", "passages played several times in a row are written once"),
    ("label_sections", "Mark sections (experimental)", "A, B, C ... with playing hints; not always reliable"),
    ("repeat_voting", "Fix notes using repeated parts",
     "compares every repetition of a passage to remove stray notes and add missed ones"),
    ("percussive", "Chucks and knocks", "muted strums are written as X, taps on the body as knocks"),
    ("legato", "Hammer-ons and pull-offs", "notes sounded by the fretting hand alone are marked H / P"),
    ("clean_titles", "Tidy video titles", 'turns "Song (Ukulele Cover)" into "Song"'),
]
TUNINGS = [("ukulele", "High G (gCEA)"), ("ukulele-lowg", "Low G (GCEA)"), ("baritone", "Baritone (DGBE)")]
ASSETS = Path(__file__).resolve().parent / "assets"
HEADER_BG = "#4a2b14"     # dark wood, matches the icon
HEADER_FG = "#f6e7c8"     # cream
HEADER_SUB = "#e0b47a"    # light wood
ACCENT = "#d3873a"        # wood, the main button
ACCENT_ACTIVE = "#e8a45c"
ACCENT_TEXT = "#3a2210"

MEDIA_TYPES = [("Video / audio", "*.mp4 *.mkv *.mov *.webm *.avi *.m4a *.mp3 *.wav *.flac *.ogg *.aac"),
               ("All files", "*.*")]


def open_path(p: Path) -> None:
    try:
        if platform.system() == "Windows":
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception:
        pass


class Cancelled(BaseException):
    """Raised inside the running job when the user presses Cancel (not an Exception, so that no fallback in the
    job catches it)."""


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        self.settings = load_settings()
        self.msgs: "queue.Queue[tuple]" = queue.Queue()
        self.result = None
        self.running = False
        self.stop = threading.Event()
        root.title(f"UkeTabPro {__version__}")
        root.minsize(600, 480)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._images = []  # keep references, Tk does not
        self._set_icon(root)
        self._header(root)
        self._dlg = None          # the Settings window while it is open
        self._make_vars()

        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        ttk.Label(frm, text="Video, audio file or YouTube link:").grid(row=0, column=0, columnspan=3, sticky="w")
        self.src = tk.StringVar()
        ttk.Entry(frm, textvariable=self.src).grid(row=1, column=0, columnspan=2, sticky="ew", **pad)
        ttk.Button(frm, text="Browse...", command=self.browse_src).grid(row=1, column=2, **pad)

        ttk.Label(frm, text="Save tabs to:").grid(row=2, column=0, sticky="w")
        self.out = tk.StringVar(value=self.settings.output_dir or str(Path.home() / "UkeTabs"))
        ttk.Entry(frm, textvariable=self.out).grid(row=3, column=0, columnspan=2, sticky="ew", **pad)
        ttk.Button(frm, text="Choose...", command=self.browse_out).grid(row=3, column=2, **pad)

        # the important choices; everything else is in Settings
        kind = ttk.LabelFrame(frm, text="What is in the recording?", padding=8)
        kind.grid(row=4, column=0, columnspan=3, sticky="ew", pady=6)
        kind.columnconfigure(1, weight=1)
        ttk.Radiobutton(kind, text="Ukulele recording", value="ukulele", variable=self.mode,
                        command=self._mode_changed).grid(row=0, column=0, sticky="w")
        ttk.Label(kind, text="a ukulele plays: the tab shows exactly what it plays", foreground="#666").grid(
            row=0, column=1, sticky="w", padx=(10, 0))
        ttk.Radiobutton(kind, text="Any music", value="arrange", variable=self.mode,
                        command=self._mode_changed).grid(row=1, column=0, sticky="w")
        ttk.Label(kind, text="band, piano, singer ...: a new ukulele version of the song", foreground="#666").grid(
            row=1, column=1, sticky="w", padx=(10, 0))
        # the tuning is always the player's choice (used for both modes; never guessed from the recording)
        ttk.Label(kind, text="Ukulele tuning").grid(row=2, column=0, sticky="w", pady=(8, 0))
        tun = ttk.Frame(kind)
        tun.grid(row=2, column=1, sticky="w", padx=(10, 0), pady=(8, 0))
        for i, (key, text) in enumerate(TUNINGS):
            ttk.Radiobutton(tun, text=text, value=key, variable=self.inst).grid(row=0, column=i, sticky="w",
                                                                              padx=(0, 12))
        ttk.Label(kind, text="Difficulty").grid(row=3, column=0, sticky="w", pady=(6, 0))
        dif = ttk.Frame(kind)
        dif.grid(row=3, column=1, sticky="w", padx=(10, 0), pady=(6, 0))
        self.diff_box = ttk.Combobox(dif, textvariable=self.difficulty, values=list(DIFFICULTIES.values()),
                                     state="readonly", width=10)
        self.diff_box.grid(row=0, column=0, sticky="w")
        ttk.Label(dif, text="Any music only", foreground="#666").grid(row=0, column=1, sticky="w", padx=(8, 0))

        bar = ttk.Frame(frm)
        bar.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(6, 4))
        bar.columnconfigure(1, weight=1)
        ttk.Button(bar, text="Settings...", command=self.open_settings).grid(row=0, column=0, padx=(0, 8))
        style = ttk.Style(root)
        try:
            style.configure("Wood.Horizontal.TProgressbar", background=ACCENT, troughcolor="#efe6d8")
        except Exception:
            pass
        self.progress = ttk.Progressbar(bar, mode="determinate", maximum=1.0, style="Wood.Horizontal.TProgressbar")
        self.progress.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.go = tk.Button(bar, text="Make tab", command=self.start, bg=ACCENT, fg=ACCENT_TEXT,
                            activebackground=ACCENT_ACTIVE, activeforeground=ACCENT_TEXT,
                            font=("TkDefaultFont", 10, "bold"), relief="flat", padx=16, pady=4,
                            cursor="hand2", disabledforeground="#8a6a4a")
        self.go.grid(row=0, column=2)
        self.open_btn = ttk.Button(bar, text="Open result", command=self.open_result, state="disabled")
        self.open_btn.grid(row=0, column=3, padx=(6, 0))
        ttk.Button(bar, text="Open folder", command=self.open_folder).grid(row=0, column=4, padx=(6, 0))

        self.lily_btn = ttk.Button(bar, text="Get LilyPond (for PDF)", command=self.get_lilypond)
        from .render.lilypond import find_lilypond

        if not find_lilypond(self.settings.lilypond_path or None):
            self.lily_btn.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))

        self.log = tk.Text(frm, height=8, wrap="word", state="disabled")
        self.log.grid(row=6, column=0, columnspan=3, sticky="nsew")
        frm.rowconfigure(6, weight=1)
        self.inst.trace_add("write", lambda *a: self._mode_changed())
        self.difficulty.trace_add("write", lambda *a: self._mode_changed())
        root.after(100, self.poll)
        self._mode_changed()

    def _make_vars(self):
        """Every choice as a Tk variable: the main window shows mode, tuning and difficulty, the Settings window
        the rest (the variables live on while that window is closed)."""
        tk = self.tk
        s = self.settings
        from .model import STYLES

        self.mode = tk.StringVar(value="ukulele")       # always starts at "Ukulele recording"
        self.inst = tk.StringVar(value=s.instrument if s.instrument in INSTRUMENTS else "ukulele")
        self.difficulty = tk.StringVar(value=DIFFICULTIES.get(s.difficulty, "Medium"))
        self.style_names = STYLES
        self.style = tk.StringVar(value=STYLES.get(s.arrange_style, STYLES["fingerstyle"]))
        self.beats = tk.StringVar(value=str(s.beats_per_bar or "auto"))
        self.title = tk.StringVar()
        self.tempo = tk.StringVar()
        self.sens = tk.DoubleVar(value=s.sensitivity)
        self.hidden = tk.BooleanVar(value=bool(s.show_hidden))
        self.features = {name: tk.BooleanVar(value=bool(getattr(s, name))) for name, *_ in FEATURES}
        self.extras = {name: tk.BooleanVar(value=bool(getattr(s, name, default)))
                       for name, _, _, default in EXTRAS}
        self.feature_boxes = {}
        self.extra_boxes = {}
        self.style_box = None

    # ------------------------------------------------------------------ settings window
    def open_settings(self):
        """All other options in one window with tabs, so the main window stays small."""
        tk, ttk = self.tk, self.ttk
        if self._dlg is not None and self._dlg.winfo_exists():
            self._dlg.lift()
            self._dlg.focus_set()
            return
        d = tk.Toplevel(self.root)
        self._dlg = d
        d.title("Settings")
        d.transient(self.root)
        d.resizable(True, True)
        d.protocol("WM_DELETE_WINDOW", self.close_settings)
        nb = ttk.Notebook(d)
        nb.pack(fill="both", expand=True, padx=10, pady=(10, 4))

        # --- General
        g = ttk.Frame(nb, padding=10)
        nb.add(g, text="General")
        g.columnconfigure(1, weight=1)
        ttk.Label(g, text="Any music style").grid(row=0, column=0, sticky="w")
        self.style_box = ttk.Combobox(g, textvariable=self.style, values=list(self.style_names.values()),
                                      state="readonly", width=20)
        self.style_box.grid(row=0, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(g, text="Beats per bar").grid(row=1, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.beats, values=["auto", "2", "3", "4", "6"], state="readonly",
                     width=5).grid(row=1, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(g, text="Note sensitivity").grid(row=2, column=0, sticky="w")
        ttk.Scale(g, from_=0.0, to=1.0, variable=self.sens).grid(row=2, column=1, sticky="ew", padx=6, pady=3)
        hid = ttk.Frame(g)
        hid.grid(row=3, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Checkbutton(hid, text="Show hidden files when browsing", variable=self.hidden,
                        state="normal" if can_switch_hidden() else "disabled").grid(row=0, column=0, sticky="w")
        ttk.Label(hid, text=hidden_hint(), foreground="#666").grid(row=0, column=1, sticky="w", padx=(10, 0))
        ttk.Separator(g).grid(row=4, column=0, columnspan=2, sticky="ew", pady=8)
        ttk.Label(g, text="For the next song only:", foreground="#666").grid(row=5, column=0, columnspan=2,
                                                                            sticky="w")
        ttk.Label(g, text="Title (optional)").grid(row=6, column=0, sticky="w")
        ttk.Entry(g, textvariable=self.title).grid(row=6, column=1, sticky="ew", padx=6, pady=3)
        ttk.Label(g, text="Tempo BPM (optional)").grid(row=7, column=0, sticky="w")
        ttk.Entry(g, textvariable=self.tempo, width=6).grid(row=7, column=1, sticky="w", padx=6, pady=3)

        # --- Clean-up
        c = ttk.Frame(nb, padding=10)
        nb.add(c, text="Clean-up")
        ttk.Label(c, text="The preset is recommended.", foreground="#666").grid(row=0, column=0, columnspan=2,
                                                                               sticky="w", pady=(0, 4))
        self.feature_boxes = {}
        for i, (name, label, hint) in enumerate(FEATURES):
            box = ttk.Checkbutton(c, text=label, variable=self.features[name])
            box.grid(row=i + 1, column=0, sticky="w")
            self.feature_boxes[name] = box
            ttk.Label(c, text=hint, foreground="#666", wraplength=330).grid(row=i + 1, column=1, sticky="w",
                                                                           padx=(10, 0))

        # --- Any music extras (hint for the box under the mouse at the bottom)
        x = ttk.Frame(nb, padding=10)
        nb.add(x, text="Any music extras")
        x.columnconfigure(0, weight=1)
        x.columnconfigure(1, weight=1)
        ttk.Label(x, text="The preset is recommended. Difficulty (in the main window) sets how much of them "
                          "goes in.", foreground="#666", wraplength=520).grid(row=0, column=0, columnspan=2,
                                                                             sticky="w", pady=(0, 4))
        hint_var = tk.StringVar(value="Point at a switch to see what it does.")
        self.extra_boxes = {}
        for i, (name, label, hint, default) in enumerate(EXTRAS):
            box = ttk.Checkbutton(x, text=label, variable=self.extras[name])
            box.grid(row=1 + i // 2, column=i % 2, sticky="w", padx=(0, 12))
            box.bind("<Enter>", lambda e, h=hint, l=label: hint_var.set(f"{l}: {h}"))
            box.bind("<Leave>", lambda e: hint_var.set("Point at a switch to see what it does."))
            self.extra_boxes[name] = box
        ttk.Label(x, textvariable=hint_var, foreground="#666", wraplength=520).grid(
            row=2 + (len(EXTRAS) - 1) // 2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        btns = ttk.Frame(d, padding=(10, 4, 10, 10))
        btns.pack(fill="x")
        ttk.Button(btns, text="Reset to defaults", command=self.reset_defaults).pack(side="left")
        ttk.Button(btns, text="Close", command=self.close_settings).pack(side="right")
        self._mode_changed()
        d.update_idletasks()
        # next to the main window, on screen
        x0 = min(self.root.winfo_rootx() + 40, max(0, d.winfo_screenwidth() - d.winfo_reqwidth()))
        y0 = min(self.root.winfo_rooty() + 40, max(0, d.winfo_screenheight() - d.winfo_reqheight() - 40))
        d.geometry(f"+{x0}+{y0}")
        d.focus_set()

    def close_settings(self):
        self._store_settings()
        if self._dlg is not None:
            self._dlg.destroy()
        self._dlg = None
        self.feature_boxes, self.extra_boxes, self.style_box = {}, {}, None

    def _alive(self, w) -> bool:
        try:
            return w is not None and bool(w.winfo_exists())
        except Exception:
            return False

    def _mode_changed(self):
        arranging = self.mode.get() == "arrange"
        if not self.running:
            self.go.configure(text="Make arrangement" if arranging else "Make tab")
        self.diff_box.configure(state="readonly" if arranging else "disabled")
        if self._alive(self.style_box):
            self.style_box.configure(state="readonly" if arranging else "disabled")
        # these only apply to ukulele recordings
        for name in ("repeat_voting", "percussive", "legato"):
            box = self.feature_boxes.get(name)
            if self._alive(box):
                box.configure(state="disabled" if arranging else "normal")
        reentrant = self.inst.get() == "ukulele"            # high G
        low_g = self.inst.get() == "ukulele-lowg"
        only = {"campanella": reentrant, "bass_line": low_g, "low_bass": low_g,
                "easy_position": self.difficulty.get() == DIFFICULTIES["easy"]}
        for name, box in self.extra_boxes.items():
            if self._alive(box):
                box.configure(state="normal" if arranging and only.get(name, True) else "disabled")

    def reset_defaults(self):
        """Tuning, options, arrangement style and switches back to the presets (the save folder and LilyPond
        location are kept)."""
        from .config import Settings

        d = Settings()
        self.mode.set("ukulele")
        self.inst.set(d.instrument)
        self.style.set(self.style_names[d.arrange_style])
        self.beats.set(str(d.beats_per_bar or "auto"))
        self.sens.set(d.sensitivity)
        self.hidden.set(d.show_hidden)
        self.title.set("")
        self.tempo.set("")
        for name, var in self.features.items():
            var.set(bool(getattr(d, name)))
        for name, var in self.extras.items():
            var.set(bool(getattr(d, name)))
        self.difficulty.set(DIFFICULTIES[d.difficulty])
        self._mode_changed()
        s = self.settings
        for f in ("instrument", "beats_per_bar", "sensitivity", "arrange_style", "difficulty", "show_hidden",
                  *self.features, *self.extras):
            setattr(s, f, getattr(d, f))
        save_settings(s)
        self.write("Settings reset to the defaults.\n")

    def _store_settings(self):
        """The window's choices into the settings file."""
        s = self.settings
        s.instrument = self.inst.get()
        s.beats_per_bar = 0 if self.beats.get() == "auto" else int(self.beats.get())
        s.sensitivity = round(float(self.sens.get()), 2)
        s.show_hidden = bool(self.hidden.get())
        for name, var in self.features.items():
            setattr(s, name, bool(var.get()))
        s.output_dir = self.out.get().strip()
        s.arrange_style = self._style_key()
        for name, var in self.extras.items():
            setattr(s, name, bool(var.get()))
        s.difficulty = next((k for k, v in DIFFICULTIES.items() if v == self.difficulty.get()), "medium")
        save_settings(s)

    def _style_key(self) -> str:
        for k, v in self.style_names.items():
            if v == self.style.get():
                return k
        return "fingerstyle"

    # ------------------------------------------------------------------ look
    def _image(self, size: int):
        p = ASSETS / f"icon-{size}.png"
        if not p.exists():
            return None
        img = self.tk.PhotoImage(file=str(p))
        self._images.append(img)
        return img

    def _set_icon(self, root):
        try:
            imgs = [i for i in (self._image(s) for s in (16, 32, 48, 64, 128)) if i is not None]
            if imgs:
                root.iconphoto(True, *imgs)
        except Exception:
            pass

    def _header(self, root):
        tk = self.tk
        bar = tk.Frame(root, bg=HEADER_BG)
        bar.pack(fill="x")
        logo = self._image(64)
        if logo is not None:
            tk.Label(bar, image=logo, bg=HEADER_BG).pack(side="left", padx=(12, 8), pady=8)
        text = tk.Frame(bar, bg=HEADER_BG)
        text.pack(side="left", pady=8)
        tk.Label(text, text="UkeTabPro", bg=HEADER_BG, fg=HEADER_FG,
                 font=("TkDefaultFont", 20, "bold")).pack(anchor="w")
        tk.Label(text, text="Tab what a ukulele plays, or turn any song into a ukulele arrangement",
                 bg=HEADER_BG, fg=HEADER_SUB).pack(anchor="w")
        tk.Label(bar, text=f"v{__version__}", bg=HEADER_BG, fg=HEADER_SUB).pack(side="right", anchor="s",
                                                                                padx=12, pady=8)

    # ------------------------------------------------------------------ ui helpers
    def browse_src(self):
        p = self._pick("Choose a video or audio file", filetypes=MEDIA_TYPES, start=self.settings.last_dir)
        if p:
            self.src.set(p)
            self.settings.last_dir = str(Path(p).parent)
            save_settings(self.settings)

    def browse_out(self):
        p = self._pick("Where should the tabs go?", folder=True, start=self.out.get().strip())
        if p:
            self.out.set(p)

    def _pick(self, title, **kw) -> str:
        p, hidden = pick(self.root, title, bool(self.hidden.get()), **kw)
        if hidden != bool(self.hidden.get()):          # changed inside the dialog
            self.hidden.set(hidden)
            self.settings.show_hidden = hidden
            save_settings(self.settings)
        return p

    def get_lilypond(self):
        from tkinter import messagebox

        if not messagebox.askyesno("LilyPond", "PDF tabs are engraved with LilyPond (free, about 100 MB).\n"
                                                "Download and install it for your user now?"):
            return
        self.lily_btn.configure(state="disabled")

        def work():
            from .render.lilypond import install_lilypond

            try:
                exe = install_lilypond(log=lambda m: self.msgs.put(("log", m)))
                self.settings.lilypond_path = exe
                save_settings(self.settings)
                self.msgs.put(("lily_ok", exe))
            except Exception as exc:  # noqa: BLE001
                self.msgs.put(("lily_fail", str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def write(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    # ------------------------------------------------------------------ work
    def start(self):
        from tkinter import messagebox

        if self.running:                               # the button says "Cancel" now
            self.stop.set()
            self.go.configure(state="disabled", text="Cancelling")
            self.write("Cancelling: stops as soon as the current step is finished ...\n")
            return
        src = self.src.get().strip()
        if not src:
            messagebox.showinfo("UkeTabPro", "Choose a file or paste a YouTube link first.")
            return
        self._store_settings()
        s = self.settings
        from .config import extras_from
        from .pipeline import Options

        opts = Options(instrument=s.instrument, mode=self.mode.get(), style=s.arrange_style, extras=extras_from(s),
                       beats_per_bar=s.beats_per_bar, sensitivity=s.sensitivity,
                       find_repeats=s.find_repeats, label_sections=s.label_sections,
                       repeat_voting=s.repeat_voting, clean_titles=s.clean_titles, percussive=s.percussive, legato=s.legato,
                       lilypond_path=s.lilypond_path or None, title=self.title.get().strip() or None,
                       tempo_hint=self._tempo_hint())
        self.running = True
        self.stop.clear()
        self.go.configure(text="Cancel")
        self.open_btn.configure(state="disabled")
        self.progress["value"] = 0
        self.write(f"\n=== {src}\n")
        threading.Thread(target=self.worker, args=(src, Path(s.output_dir or Path.home() / "UkeTabs"), opts),
                         daemon=True).start()

    def _tempo_hint(self):
        try:
            v = float(self.tempo.get().replace(",", "."))
            return v if 30 <= v <= 300 else None
        except ValueError:
            return None

    def worker(self, src, out, opts):
        from .pipeline import transcribe

        def say(kind):
            def put(value):
                if self.stop.is_set():
                    raise Cancelled
                self.msgs.put((kind, value))
            return put

        try:
            res = transcribe(src, out, opts, log=say("log"), progress=say("progress"))
            self.msgs.put(("done", res))
        except Cancelled:
            self.msgs.put(("cancelled", None))
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.msgs.put(("error", f"{exc}\n\n{traceback.format_exc(limit=3)}"))

    def poll(self):
        from tkinter import messagebox

        try:
            while True:
                kind, val = self.msgs.get_nowait()
                if kind == "log":
                    self.write(val + "\n")
                elif kind == "progress":
                    self.progress["value"] = val
                elif kind == "done":
                    self.result = val
                    self._finished()
                    self.open_btn.configure(state="normal")
                    for w in val.warnings:
                        self.write(f"Note: {w}\n")
                    self.write("Done.\n")
                elif kind == "lily_ok":
                    self.lily_btn.grid_remove()
                    self.write("LilyPond is ready. PDFs will be created from now on.\n")
                elif kind == "lily_fail":
                    self.lily_btn.configure(state="normal")
                    self.write(f"LilyPond install failed: {val}\nInstall it from lilypond.org instead.\n")
                elif kind == "cancelled":
                    self._finished()
                    self.progress["value"] = 0
                    if self.result:                    # the tab made before is still there
                        self.open_btn.configure(state="normal")
                    self.write("Cancelled.\n")
                elif kind == "error":
                    self._finished()
                    self.write(f"Error: {val}\n")
                    messagebox.showerror("UkeTabPro", str(val).split("\n\n")[0])
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def close(self):
        """The window is closed: keep the choices for the next start."""
        try:
            self._store_settings()
        except Exception:  # noqa: BLE001 - e.g. a read-only settings folder must not keep the window open
            pass
        self.root.destroy()

    def _finished(self):
        self.running = False
        self.go.configure(state="normal")
        self._mode_changed()                           # the button's own text again

    def open_folder(self):
        p = Path(self.out.get().strip() or Path.home() / "UkeTabs").expanduser()
        if p.is_dir():
            open_path(p)
        else:
            self.write(f"The folder {p} does not exist yet; it is made with the first tab.\n")

    def open_result(self):
        if not self.result:
            return
        f = self.result.files
        open_path(f.get("pdf") or f.get("musicxml") or f.get("txt") or next(iter(f.values())))


def main() -> None:
    if platform.system() == "Windows":
        try:  # own taskbar entry and icon instead of Python's
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("UkeTabPro.App")
        except Exception:
            pass
    try:
        import tkinter as tk
    except ImportError:
        raise SystemExit("The window needs tkinter. On Linux install it with your package manager, e.g. "
                         "`sudo apt install python3-tk`, or use the command line: uketabpro tab <file-or-link>")
    root = tk.Tk()
    try:
        from tkinter import ttk

        style = ttk.Style(root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
