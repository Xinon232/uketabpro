"""Command line interface.

    uketabpro                       open the GUI
    uketabpro tab INPUT [options]   video/audio file or YouTube link -> tab files
    uketabpro setup-lilypond        download LilyPond (needed for PDF output)
    uketabpro doctor                check that everything is installed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import load_settings, save_settings
from .model import DIFFICULTIES, EXTRAS, INSTRUMENTS


def _cmd_tab(args) -> int:
    from .pipeline import Options, transcribe

    s = load_settings()
    from .config import extras_from

    extras = extras_from(s)
    if args.difficulty:
        extras.difficulty = args.difficulty
    for name, _, _, default in EXTRAS:
        flag = getattr(args, ("no_" if default else "") + name)
        if flag:
            setattr(extras, name, not default)
    formats = [f.strip() for f in args.formats.split(",")] if args.formats else ["pdf", "musicxml", "txt", "json"]
    opts = Options(
        instrument=args.instrument or s.instrument,
        mode=args.mode,
        style=args.style or s.arrange_style,
        extras=extras,
        beats_per_bar=args.beats or s.beats_per_bar,
        tempo_hint=args.tempo,
        sensitivity=args.sensitivity if args.sensitivity is not None else s.sensitivity,
        find_repeats=s.find_repeats and not args.no_repeats,
        label_sections=(s.label_sections or args.sections) and not args.no_sections,
        repeat_voting=s.repeat_voting and not args.no_voting,
        clean_titles=s.clean_titles and not args.no_title_cleanup,
        percussive=s.percussive and not args.no_percussive,
        legato=s.legato and not args.no_legato,
        lilypond_path=s.lilypond_path or None,
        formats=formats,
        title=args.title,
        start=args.start,
        end=args.end,
        cookies_from_browser=args.cookies_from_browser,
    )
    out = Path(args.output or s.output_dir or Path.cwd())
    try:
        res = transcribe(args.input, out, opts)
    except Exception as exc:  # noqa: BLE001 - show a clean message on the command line
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for w in res.warnings:
        print(f"Warning: {w}")
    return 0


def _cmd_setup_lilypond(args) -> int:
    from .render.lilypond import find_lilypond, install_lilypond

    exe = find_lilypond(load_settings().lilypond_path or None)
    if exe and not args.force:
        print(f"LilyPond already available: {exe}")
        return 0
    try:
        exe = install_lilypond()
    except Exception as exc:  # noqa: BLE001
        print(f"Could not install LilyPond automatically: {exc}\n"
              "Download it from https://lilypond.org/download.html and either put it on PATH or run "
              "`uketabpro config lilypond_path <path-to-lilypond>`.", file=sys.stderr)
        return 1
    s = load_settings()
    s.lilypond_path = exe
    save_settings(s)
    return 0


def _cmd_doctor(args) -> int:
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            detail = fn()
            print(f"  [ok]   {name}: {detail}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  [FAIL] {name}: {exc}")

    print(f"uketabpro {__version__}  (Python {sys.version.split()[0]})")
    check("ffmpeg", lambda: __import__("uketabpro.media", fromlist=["x"]).ffmpeg_exe())
    check("onnxruntime", lambda: __import__("onnxruntime").__version__)
    check("librosa", lambda: __import__("librosa").__version__)
    check("yt-dlp", lambda: __import__("yt_dlp").version.__version__)

    def js_runtime():
        from .media import deno_exe

        exe = deno_exe()
        if not exe:
            raise RuntimeError("Deno not found - some YouTube links may fail (pip install \"yt-dlp[default,deno]\")")
        return exe

    check("YouTube support (Deno)", js_runtime)

    def lily():
        from .render.lilypond import find_lilypond

        exe = find_lilypond(load_settings().lilypond_path or None)
        if not exe:
            raise RuntimeError("not found (PDF output disabled) - run `uketabpro setup-lilypond`")
        return exe

    check("LilyPond", lily)

    def gui():
        import tkinter  # noqa: F401

        return "tkinter available"

    check("GUI", gui)
    return 0 if ok else 1


def _cmd_config(args) -> int:
    s = load_settings()
    if args.name is None:
        for k, v in vars(s).items():
            print(f"{k} = {v}")
        return 0
    if not hasattr(s, args.name):
        print(f"Unknown setting '{args.name}'", file=sys.stderr)
        return 1
    cur = getattr(s, args.name)
    val = args.value
    if isinstance(cur, bool):
        val = val.lower() in ("1", "true", "yes", "on")
    elif isinstance(cur, int):
        val = int(val)
    elif isinstance(cur, float):
        val = float(val)
    setattr(s, args.name, val)
    save_settings(s)
    print(f"{args.name} = {val}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="uketabpro", description="Tab what a ukulele plays, or turn any song into a ukulele arrangement (from videos, audio files and YouTube links).")
    p.add_argument("--version", action="version", version=f"uketabpro {__version__}")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("tab", help="make a tab from a file or link")
    t.add_argument("input", help="video/audio file or YouTube link")
    t.add_argument("-o", "--output", help="output folder (default: current folder)")
    t.add_argument("--instrument", choices=list(INSTRUMENTS), help="tuning (default: ukulele = GCEA high G)")
    t.add_argument("--mode", choices=["ukulele", "arrange"], default="ukulele",
                   help="ukulele = transcribe a ukulele recording (default); arrange = any music (band, piano, "
                        "singer ...) arranged for ukulele")
    t.add_argument("--style", choices=["fingerstyle", "chordmelody", "melody", "chords"],
                   help="with --mode arrange: fingerstyle = tune on top of a picked accompaniment (default), "
                        "chordmelody = tune with chord shapes on chord changes, melody = the tune only, "
                        "chords = chord shapes + strumming")
    t.add_argument("--beats", type=int, choices=[2, 3, 4, 6], help="beats per bar (default: detect 3 or 4)")
    t.add_argument("--tempo", type=float, help="approximate tempo in BPM, if the detected one is off")
    t.add_argument("--sensitivity", type=float, help="0..1, higher keeps quieter notes (default 0.5)")
    t.add_argument("--title", help="title printed on the tab")
    t.add_argument("--start", type=float, help="start time in seconds")
    t.add_argument("--end", type=float, help="end time in seconds")
    t.add_argument("--formats", help="comma list of pdf,musicxml,txt,json")
    t.add_argument("--cookies-from-browser", metavar="BROWSER",
                   help="for YouTube bot checks: use your login from firefox, chrome, edge, ...")
    f = t.add_argument_group("automatic features (switch off here or in the window)")
    f.add_argument("--no-repeats", action="store_true", help="write every bar out, no repeat signs")
    f.add_argument("--sections", action="store_true", help="mark sections A, B, C ... (experimental, off by default)")
    f.add_argument("--no-sections", action="store_true", help=argparse.SUPPRESS)
    f.add_argument("--no-voting", action="store_true",
                   help="do not fix notes by comparing passages that are played several times")
    f.add_argument("--no-title-cleanup", action="store_true", help="keep the video title as it is")
    f.add_argument("--no-percussive", action="store_true", help="do not write chucks (X) and knocks")
    f.add_argument("--no-legato", action="store_true", help="do not write hammer-ons and pull-offs")
    x = t.add_argument_group("extras for --mode arrange (defaults: the recommended set)")
    x.add_argument("--difficulty", choices=list(DIFFICULTIES), help="how much of the extras goes in (default medium)")
    for name, label, hint, default in EXTRAS:
        opt = ("--no-" if default else "--") + name.replace("_", "-")
        x.add_argument(opt, dest=("no_" if default else "") + name, action="store_true",
                       help=("leave out: " if default else "add: ") + hint)
    t.add_argument("--no-llm", action="store_true", help=argparse.SUPPRESS)  # old option, AI review removed
    t.set_defaults(func=_cmd_tab)

    sl = sub.add_parser("setup-lilypond", help="download LilyPond for PDF output")
    sl.add_argument("--force", action="store_true")
    sl.set_defaults(func=_cmd_setup_lilypond)

    d = sub.add_parser("doctor", help="check the installation")
    d.set_defaults(func=_cmd_doctor)

    c = sub.add_parser("config", help="show or change a setting")
    c.add_argument("name", nargs="?")
    c.add_argument("value", nargs="?")
    c.set_defaults(func=_cmd_config)

    gp = sub.add_parser("gui", help="open the window")
    gp.set_defaults(func=lambda a: __import__("uketabpro.gui", fromlist=["main"]).main() or 0)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        try:
            from .gui import main as gui_main
        except ImportError:
            parser.print_help()
            return 0
        gui_main()
        return 0
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
