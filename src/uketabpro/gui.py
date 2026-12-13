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


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        self.settings = load_settings()
        self.msgs: "queue.Queue[tuple]" = queue.Queue()
        self.result = None
        root.title(f"UkeTabPro {__version__}")
        root.minsize(640, 810)
        self._images = []  # keep references, Tk does not
        self._set_icon(root)
        self._header(root)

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

        kind = ttk.LabelFrame(frm, text="What is in the recording?", padding=8)
        kind.grid(row=4, column=0, columnspan=3, sticky="ew", pady=6)
        kind.columnconfigure(2, weight=1)
        self.mode = tk.StringVar(value="ukulele")       # always starts at "Ukulele recording"
        ttk.Radiobutton(kind, text="Ukulele recording", value="ukulele", variable=self.mode,
                        command=self._mode_changed).grid(row=0, column=0, sticky="w")
        ttk.Label(kind, text="a ukulele plays: the tab shows exactly what it plays", foreground="#666").grid(
            row=0, column=1, columnspan=2, sticky="w", padx=(10, 0))
        ttk.Radiobutton(kind, text="Any music", value="arrange", variable=self.mode,
                        command=self._mode_changed).grid(row=1, column=0, sticky="w")
        ttk.Label(kind, text="band, piano, singer ...: a new ukulele version, as", foreground="#666").grid(
            row=1, column=1, sticky="w", padx=(10, 6))
        # the tuning is always the player's choice (used for both modes; never guessed from the recording)
        ttk.Label(kind, text="Ukulele tuning").grid(row=2, column=0, sticky="w", pady=(8, 0))
        tun = ttk.Frame(kind)
        tun.grid(row=2, column=1, columnspan=2, sticky="w", padx=(10, 0), pady=(8, 0))
        inst = self.settings.instrument if self.settings.instrument in INSTRUMENTS else "ukulele"
        self.inst = tk.StringVar(value=inst)
        for i, (key, text) in enumerate(TUNINGS):
            ttk.Radiobutton(tun, text=text, value=key, variable=self.inst).grid(row=0, column=i, sticky="w",
                                                                              padx=(0, 12))
        from .model import STYLES

        self.style_names = STYLES
        style_label = STYLES.get(self.settings.arrange_style, STYLES["fingerstyle"])
        self.style = tk.StringVar(value=style_label)
        self.style_box = ttk.Combobox(kind, textvariable=self.style, values=list(STYLES.values()),
                                      state="disabled", width=20)
        self.style_box.grid(row=1, column=2, sticky="w")

        opts = ttk.LabelFrame(frm, text="Options", padding=8)
        opts.grid(row=5, column=0, columnspan=3, sticky="ew", pady=6)
        opts.columnconfigure(3, weight=1)
        ttk.Label(opts, text="Beats per bar").grid(row=0, column=0, sticky="w")
        self.beats = tk.StringVar(value=str(self.settings.beats_per_bar or "auto"))
        ttk.Combobox(opts, textvariable=self.beats, values=["auto", "2", "3", "4", "6"], state="readonly",
                     width=5).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(opts, text="Title (optional)").grid(row=1, column=0, sticky="w")
        self.title = tk.StringVar()
        ttk.Entry(opts, textvariable=self.title).grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        ttk.Label(opts, text="Tempo BPM (optional)").grid(row=1, column=2, sticky="e")
        self.tempo = tk.StringVar()
        ttk.Entry(opts, textvariable=self.tempo, width=6).grid(row=1, column=3, sticky="w", padx=6)
        ttk.Label(opts, text="Note sensitivity").grid(row=2, column=0, sticky="w")
        self.sens = tk.DoubleVar(value=self.settings.sensitivity)
        ttk.Scale(opts, from_=0.0, to=1.0, variable=self.sens).grid(row=2, column=1, columnspan=3, sticky="ew", padx=6)

        auto = ttk.LabelFrame(frm, text="Automatic clean-up (the preset is recommended)", padding=8)
        auto.grid(row=6, column=0, columnspan=3, sticky="ew", pady=6)
        auto.columnconfigure(1, weight=1)
        self.features = {}
        self.feature_boxes = {}
        for i, (name, label, hint) in enumerate(FEATURES):
            var = tk.BooleanVar(value=bool(getattr(self.settings, name)))
            self.features[name] = var
            box = ttk.Checkbutton(auto, text=label, variable=var)
            box.grid(row=i, column=0, sticky="w")
            self.feature_boxes[name] = box
            ttk.Label(auto, text=hint, foreground="#666").grid(row=i, column=1, sticky="w", padx=(10, 0))
        ttk.Button(auto, text="Reset to defaults", command=self.reset_defaults).grid(
            row=len(FEATURES), column=0, columnspan=2, sticky="e", pady=(6, 0))

        # extras for "Any music" (only active in that mode); hints appear under the boxes on mouse-over
        xf = ttk.LabelFrame(frm, text="Any music: extras (the preset is recommended)", padding=8)
        xf.grid(row=7, column=0, columnspan=3, sticky="ew", pady=6)
        for c in range(3):
            xf.columnconfigure(c, weight=1)
        top = ttk.Frame(xf)
        top.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        ttk.Label(top, text="Difficulty").grid(row=0, column=0, sticky="w")
        self.difficulty = tk.StringVar(value=DIFFICULTIES.get(self.settings.difficulty, "Medium"))
        self.diff_box = ttk.Combobox(top, textvariable=self.difficulty, values=list(DIFFICULTIES.values()),
                                     state="readonly", width=10)
        self.diff_box.grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(top, text="sets how many fills, techniques and bass notes go in", foreground="#666").grid(
            row=0, column=2, sticky="w", padx=(6, 0))
        self.extras = {}
        self.extra_boxes = {}
        hint_var = tk.StringVar(value="")
        for i, (name, label, hint, default) in enumerate(EXTRAS):
            var = tk.BooleanVar(value=bool(getattr(self.settings, name, default)))
            self.extras[name] = var
            box = ttk.Checkbutton(xf, text=label, variable=var)
            box.grid(row=1 + i // 3, column=i % 3, sticky="w", padx=(0, 8))
            box.bind("<Enter>", lambda e, h=hint, l=label: hint_var.set(f"{l}: {h}"))
            box.bind("<Leave>", lambda e: hint_var.set(""))
            self.extra_boxes[name] = box
        ttk.Label(xf, textvariable=hint_var, foreground="#666").grid(
            row=2 + (len(EXTRAS) - 1) // 3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.inst.trace_add("write", lambda *a: self._mode_changed())
        self.difficulty.trace_add("write", lambda *a: self._mode_changed())

        bar = ttk.Frame(frm)
        bar.grid(row=8, column=0, columnspan=3, sticky="ew", pady=4)
        bar.columnconfigure(0, weight=1)
        style = ttk.Style(root)
        try:
            style.configure("Wood.Horizontal.TProgressbar", background=ACCENT, troughcolor="#efe6d8")
        except Exception:
            pass
        self.progress = ttk.Progressbar(bar, mode="determinate", maximum=1.0, style="Wood.Horizontal.TProgressbar")
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.go = tk.Button(bar, text="Make tab", command=self.start, bg=ACCENT, fg=ACCENT_TEXT,
                            activebackground=ACCENT_ACTIVE, activeforeground=ACCENT_TEXT,
                            font=("TkDefaultFont", 10, "bold"), relief="flat", padx=16, pady=4,
                            cursor="hand2", disabledforeground="#8a6a4a")
        self.go.grid(row=0, column=1)
        self.open_btn = ttk.Button(bar, text="Open result", command=self.open_result, state="disabled")
        self.open_btn.grid(row=0, column=2, padx=(6, 0))

        self.lily_btn = ttk.Button(bar, text="Get LilyPond (for PDF)", command=self.get_lilypond)
        from .render.lilypond import find_lilypond

        if not find_lilypond(self.settings.lilypond_path or None):
            self.lily_btn.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        self.log = tk.Text(frm, height=7, wrap="word", state="disabled")
        self.log.grid(row=9, column=0, columnspan=3, sticky="nsew")
        frm.rowconfigure(9, weight=1)
        root.after(100, self.poll)
        self._mode_changed()

    def _mode_changed(self):
        arranging = self.mode.get() == "arrange"
        self.style_box.configure(state="readonly" if arranging else "disabled")
        # these only apply to ukulele recordings
        for name in ("repeat_voting", "percussive", "legato"):
            self.feature_boxes[name].configure(state="disabled" if arranging else "normal")
        self.go.configure(text="Make arrangement" if arranging else "Make tab")
        if hasattr(self, "extra_boxes"):
            reentrant = self.inst.get() == "ukulele"            # high G
            low_g = self.inst.get() == "ukulele-lowg"
            only = {"campanella": reentrant, "bass_line": low_g, "low_bass": low_g,
                    "easy_position": self.difficulty.get() == DIFFICULTIES["easy"]}
            for name, box in self.extra_boxes.items():
                box.configure(state="normal" if arranging and only.get(name, True) else "disabled")
            self.diff_box.configure(state="readonly" if arranging else "disabled")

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
        self.title.set("")
        self.tempo.set("")
        for name, var in self.features.items():
            var.set(bool(getattr(d, name)))
        for name, var in self.extras.items():
            var.set(bool(getattr(d, name)))
        self.difficulty.set(DIFFICULTIES[d.difficulty])
        self._mode_changed()
        s = self.settings
        for f in ("instrument", "beats_per_bar", "sensitivity", "arrange_style", "difficulty", *self.features,
                  *self.extras):
            setattr(s, f, getattr(d, f))
        save_settings(s)
        self.write("Settings reset to the defaults.\n")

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
        from tkinter import filedialog

        p = filedialog.askopenfilename(title="Choose a video or audio file", filetypes=MEDIA_TYPES)
        if p:
            self.src.set(p)

    def browse_out(self):
        from tkinter import filedialog

        p = filedialog.askdirectory(title="Where should the tabs go?")
        if p:
            self.out.set(p)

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

        src = self.src.get().strip()
        if not src:
            messagebox.showinfo("UkeTabPro", "Choose a file or paste a YouTube link first.")
            return
        s = self.settings
        s.instrument = self.inst.get()
        s.beats_per_bar = 0 if self.beats.get() == "auto" else int(self.beats.get())
        s.sensitivity = round(float(self.sens.get()), 2)
        for name, var in self.features.items():
            setattr(s, name, bool(var.get()))
        s.output_dir = self.out.get().strip()
        s.arrange_style = self._style_key()
        for name, var in self.extras.items():
            setattr(s, name, bool(var.get()))
        s.difficulty = next((k for k, v in DIFFICULTIES.items() if v == self.difficulty.get()), "medium")
        save_settings(s)
        from .config import extras_from
        from .pipeline import Options

        opts = Options(instrument=s.instrument, mode=self.mode.get(), style=s.arrange_style, extras=extras_from(s),
                       beats_per_bar=s.beats_per_bar, sensitivity=s.sensitivity,
                       find_repeats=s.find_repeats, label_sections=s.label_sections,
                       repeat_voting=s.repeat_voting, clean_titles=s.clean_titles, percussive=s.percussive, legato=s.legato,
                       lilypond_path=s.lilypond_path or None, title=self.title.get().strip() or None,
                       tempo_hint=self._tempo_hint())
        self.go.configure(state="disabled")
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

        try:
            res = transcribe(src, out, opts, log=lambda m: self.msgs.put(("log", m)),
                             progress=lambda f: self.msgs.put(("progress", f)))
            self.msgs.put(("done", res))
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
                    self.go.configure(state="normal")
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
                elif kind == "error":
                    self.go.configure(state="normal")
                    self.write(f"Error: {val}\n")
                    messagebox.showerror("UkeTabPro", str(val).split("\n\n")[0])
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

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
