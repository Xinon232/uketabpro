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
from .config import DEFAULT_MODEL, get_api_key, load_settings, mask, save_api_key, save_settings
from .model import INSTRUMENTS

MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"]
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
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
        root.minsize(620, 520)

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

        opts = ttk.LabelFrame(frm, text="Options", padding=8)
        opts.grid(row=4, column=0, columnspan=3, sticky="ew", pady=6)
        opts.columnconfigure(3, weight=1)
        ttk.Label(opts, text="Tuning").grid(row=0, column=0, sticky="w")
        self.inst = tk.StringVar(value=self.settings.instrument)
        ttk.Combobox(opts, textvariable=self.inst, values=list(INSTRUMENTS), state="readonly", width=14).grid(
            row=0, column=1, sticky="w", padx=6)
        ttk.Label(opts, text="Beats per bar").grid(row=0, column=2, sticky="e")
        self.beats = tk.StringVar(value=str(self.settings.beats_per_bar or "auto"))
        ttk.Combobox(opts, textvariable=self.beats, values=["auto", "2", "3", "4", "6"], state="readonly",
                     width=5).grid(row=0, column=3, sticky="w", padx=6)
        ttk.Label(opts, text="Title (optional)").grid(row=1, column=0, sticky="w")
        self.title = tk.StringVar()
        ttk.Entry(opts, textvariable=self.title).grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        ttk.Label(opts, text="Tempo BPM (optional)").grid(row=1, column=2, sticky="e")
        self.tempo = tk.StringVar()
        ttk.Entry(opts, textvariable=self.tempo, width=6).grid(row=1, column=3, sticky="w", padx=6)
        ttk.Label(opts, text="Note sensitivity").grid(row=2, column=0, sticky="w")
        self.sens = tk.DoubleVar(value=self.settings.sensitivity)
        ttk.Scale(opts, from_=0.0, to=1.0, variable=self.sens).grid(row=2, column=1, columnspan=2, sticky="ew", padx=6)
        self.repeats = tk.BooleanVar(value=self.settings.find_repeats)
        ttk.Checkbutton(opts, text="Use repeat signs", variable=self.repeats).grid(row=2, column=3, sticky="w")

        llm = ttk.LabelFrame(frm, text="AI review (optional, uses your Anthropic API key)", padding=8)
        llm.grid(row=5, column=0, columnspan=3, sticky="ew", pady=6)
        llm.columnconfigure(1, weight=1)
        self.use_llm = tk.BooleanVar(value=self.settings.use_llm)
        ttk.Checkbutton(llm, text="Turn on AI review (cleans up notes, names sections, finds repeats)",
                        variable=self.use_llm, command=self.toggle_llm).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(llm, text="API key").grid(row=1, column=0, sticky="w")
        self.key = tk.StringVar()
        self.key_entry = ttk.Entry(llm, textvariable=self.key, show="•")
        self.key_entry.grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        self.key_btn = ttk.Button(llm, text="Save key", command=self.save_key)
        self.key_btn.grid(row=1, column=2)
        self.key_status = ttk.Label(llm, text="")
        self.key_status.grid(row=2, column=1, columnspan=2, sticky="w", padx=6)
        ttk.Label(llm, text="Model").grid(row=3, column=0, sticky="w")
        row = ttk.Frame(llm)
        row.grid(row=3, column=1, columnspan=2, sticky="w", padx=6)
        self.model = tk.StringVar(value=self.settings.model or DEFAULT_MODEL)
        self.model_box = ttk.Combobox(row, textvariable=self.model, values=MODELS, width=22)
        self.model_box.pack(side="left")
        ttk.Label(row, text="Effort").pack(side="left", padx=(12, 4))
        self.effort = tk.StringVar(value=self.settings.effort)
        self.effort_box = ttk.Combobox(row, textvariable=self.effort, values=EFFORTS, state="readonly", width=8)
        self.effort_box.pack(side="left")
        self.refresh_key_status()
        self.toggle_llm()

        bar = ttk.Frame(frm)
        bar.grid(row=6, column=0, columnspan=3, sticky="ew", pady=4)
        bar.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(bar, mode="determinate", maximum=1.0)
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.go = ttk.Button(bar, text="Make tab", command=self.start)
        self.go.grid(row=0, column=1)
        self.open_btn = ttk.Button(bar, text="Open result", command=self.open_result, state="disabled")
        self.open_btn.grid(row=0, column=2, padx=(6, 0))

        self.lily_btn = ttk.Button(bar, text="Get LilyPond (for PDF)", command=self.get_lilypond)
        from .render.lilypond import find_lilypond

        if not find_lilypond(self.settings.lilypond_path or None):
            self.lily_btn.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        self.log = tk.Text(frm, height=10, wrap="word", state="disabled")
        self.log.grid(row=7, column=0, columnspan=3, sticky="nsew")
        frm.rowconfigure(7, weight=1)
        root.after(100, self.poll)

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

    def toggle_llm(self):
        state = "normal" if self.use_llm.get() else "disabled"
        for w in (self.key_entry, self.key_btn, self.model_box):
            w.configure(state=state)
        self.effort_box.configure(state="readonly" if self.use_llm.get() else "disabled")

    def refresh_key_status(self):
        key, where = get_api_key()
        if key:
            self.key_status.configure(text=f"Key in use: {mask(key)} ({where})")
        else:
            self.key_status.configure(text="No key saved. Get one at console.anthropic.com (API keys).")

    def save_key(self):
        from tkinter import messagebox

        k = self.key.get().strip()
        if not k:
            messagebox.showinfo("API key", "Paste your Anthropic API key into the field first.")
            return
        where = save_api_key(k)
        self.key.set("")
        self.refresh_key_status()
        self.write(f"API key saved to the {where}.\n")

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
        s.sensitivity, s.find_repeats = round(float(self.sens.get()), 2), bool(self.repeats.get())
        s.use_llm, s.model, s.effort = bool(self.use_llm.get()), self.model.get().strip(), self.effort.get()
        s.output_dir = self.out.get().strip()
        save_settings(s)
        key = None
        if s.use_llm:
            pending = self.key.get().strip()
            if pending:
                self.save_key()
            key, _ = get_api_key()
            if not key:
                if not messagebox.askyesno("UkeTabPro", "AI review is on but no API key is saved.\n"
                                                         "Continue without AI review?"):
                    return
        from .pipeline import Options

        opts = Options(instrument=s.instrument, beats_per_bar=s.beats_per_bar, sensitivity=s.sensitivity,
                       find_repeats=s.find_repeats, use_llm=bool(s.use_llm and key), api_key=key, model=s.model,
                       effort=s.effort, lilypond_path=s.lilypond_path or None, title=self.title.get().strip() or None,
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
