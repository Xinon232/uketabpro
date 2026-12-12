"""End-to-end: source (file or link) -> analysis -> tab -> PDF / MusicXML / text / JSON."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import media
from .analysis import analyze, detect_strums_and_accents
from .fretting import assign_frets
from .model import INSTRUMENTS, STYLES, ArrangeExtras, Score
from .render.lilypond import render_pdf
from .render.musicxml import write_musicxml
from .render.text import to_text
from . import songform


MODES = {"ukulele": "Ukulele recording", "arrange": "Any music (arrange for ukulele)"}


@dataclass
class Options:
    instrument: str = "ukulele"
    mode: str = "ukulele"           # "ukulele": transcribe a ukulele recording; "arrange": any music
    style: str = "fingerstyle"      # arrangement style for mode "arrange" (see arrange.STYLES)
    extras: ArrangeExtras = field(default_factory=ArrangeExtras)   # difficulty and extras for mode "arrange"
    beats_per_bar: int = 0          # 0 = detect 3/4 or 4/4
    tempo_hint: Optional[float] = None
    sensitivity: float = 0.5
    # automatic clean-up and structure features (see config.Settings)
    find_repeats: bool = True
    label_sections: bool = False   # experimental
    repeat_voting: bool = True
    clean_titles: bool = True
    percussive: bool = True
    legato: bool = True             # hammer-ons / pull-offs in ukulele recordings
    lilypond_path: Optional[str] = None
    formats: List[str] = field(default_factory=lambda: ["pdf", "musicxml", "txt", "json"])
    title: Optional[str] = None
    start: Optional[float] = None
    end: Optional[float] = None
    cookies_from_browser: Optional[str] = None


@dataclass
class Result:
    score: Score
    files: Dict[str, Path]
    warnings: List[str]


def _slug(s: str) -> str:
    s = re.sub(r"[^\w\- ]+", "", s, flags=re.UNICODE).strip().replace(" ", "_")
    return s[:60] or "tab"


def transcribe(source: str, out_dir: Path, opts: Options, log: Callable[[str], None] = print,
               progress: Callable[[float], None] = lambda f: None) -> Result:
    import warnings

    with warnings.catch_warnings():
        # librosa/numpy warnings about short or quiet passages are not useful to users
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        return _transcribe(source, out_dir, opts, log, progress)


def _transcribe(source: str, out_dir: Path, opts: Options, log: Callable[[str], None],
                progress: Callable[[float], None]) -> Result:
    if opts.instrument not in INSTRUMENTS:
        raise ValueError(f"Unknown instrument '{opts.instrument}'. Choose from: {', '.join(INSTRUMENTS)}")
    inst = INSTRUMENTS[opts.instrument]
    warnings: List[str] = []
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    progress(0.02)
    with tempfile.TemporaryDirectory(prefix="uketabpro_") as tmp:
        m = media.load(source, Path(tmp), log, opts.start, opts.end, opts.cookies_from_browser)
    progress(0.15)

    if opts.mode not in MODES:
        raise ValueError(f"Unknown mode '{opts.mode}'. Choose from: {', '.join(MODES)}")
    arranging = opts.mode == "arrange"
    if arranging:
        from .analysis import Analysis
        from .arrange import arrange

        log(f"Arranging for ukulele: {STYLES.get(opts.style, opts.style)}")
        bars, info = arrange(m.audio, inst, opts.style, opts.beats_per_bar, opts.tempo_hint, opts.sensitivity, log,
                             extras=opts.extras)
        an = Analysis(notes=info["melody"], activations=info["activations"], act_fps=info["act_fps"],
                      chroma=info["chroma"], onset_env=info["onset_env"], eighths=None, tempo=info["tempo"],
                      downbeats=[])
        extra = {"grid": info["grid"], "key": info["key"], "beats_per_bar": info["beats_per_bar"],
                 "swing": info["swing"]}
    else:
        an, bars, extra = analyze(m.audio, inst, opts.beats_per_bar, opts.tempo_hint, opts.sensitivity, log,
                                  percussive=opts.percussive, legato=opts.legato)
    progress(0.6)
    tonic, mode = extra["key"]
    from .analysis import spell
    for b in bars:          # Db major rather than C# major, Gb rather than F#, G# in E major ...
        b.chords = [(sl, spell(lab, (tonic, mode))) for sl, lab in b.chords]
    tonic = spell(tonic, (tonic, mode))
    title = opts.title or m.title
    if opts.clean_titles and not opts.title:
        title = songform.clean_title(title)
    score = Score(title=title, instrument_key=opts.instrument, tempo=an.tempo,
                  beats_per_bar=extra["beats_per_bar"], key=f"{tonic} {mode}", bars=bars, source=m.source,
                  arrangement=STYLES[opts.style].split(" (")[0].lower() if arranging else "",
                  swing=bool(extra.get("swing")))
    log(f"Key: {score.key}")
    if arranging and info["semis"]:
        o = (spell(info["original_key"][0], info["original_key"]), info["original_key"][1])
        capo = (-info["semis"]) % 12
        tip = (f"To play along with the recording, put a capo on fret {capo}." if capo <= 5 else
               f"The recording sounds {12 - capo} semitone(s) lower than this arrangement.")
        warnings.append(f"Arranged in {score.key} to suit the ukulele (the recording is in {o[0]} {o[1]}). {tip}")
        score.notes.append(f"Arranged in {score.key} (the recording is in {o[0]} {o[1]}). {tip}")

    form = None
    if opts.find_repeats or opts.label_sections or opts.repeat_voting:
        log("Looking for repeated parts ...")
        form = songform.analyze_form(score, an, extra)
    if opts.repeat_voting and form is not None and not arranging:
        removed, added = songform.vote(score, form, an, extra)
        if removed or added:
            log(f"  repeated parts: removed {removed} stray note(s), added {added} missed note(s)")
    progress(0.75)

    log("Choosing strings and frets ...")
    assign_frets(score.bars, inst)
    if not arranging and opts.legato:
        from .analysis import apply_legato
        n_leg = apply_legato(score.bars, inst)
        if n_leg:
            log(f"  {n_leg} hammer-on(s)/pull-off(s)")
    if not arranging:      # arrangements set their own strum marks
        detect_strums_and_accents([b.events for b in score.bars], extra["quantized"], an.onset_env, extra["grid"])
    if form is not None and opts.label_sections:
        score.sections = songform.label_sections(score, form)
        if score.sections:
            log("  sections: " + ", ".join(f"{s.name} (bar {s.start_bar + 1})" for s in score.sections))
    if form is not None and opts.find_repeats:
        score.repeats = songform.find_repeats(score, form)
        if score.repeats:
            log(f"  {len(score.repeats)} passage(s) written with repeat signs")
    progress(0.85)

    base = out_dir / _slug(score.title)
    files: Dict[str, Path] = {}
    if "json" in opts.formats:
        p = base.with_suffix(".json")
        p.write_text(json.dumps(score.to_dict(), indent=1), encoding="utf-8")
        files["json"] = p
    if "txt" in opts.formats:
        p = base.with_suffix(".txt")
        p.write_text(to_text(score), encoding="utf-8")
        files["txt"] = p
    if "musicxml" in opts.formats:
        files["musicxml"] = write_musicxml(score, base.with_suffix(".musicxml"))
    if "pdf" in opts.formats:
        pdf = render_pdf(score, base, opts.lilypond_path, log)
        files["ly"] = base.with_suffix(".ly")
        if pdf:
            files["pdf"] = pdf
        else:
            warnings.append("No PDF was made (LilyPond missing or failed). The other formats were written.")
    progress(1.0)
    for k, p in files.items():
        log(f"  {k:9s} {p}")
    return Result(score=score, files=files, warnings=warnings)
