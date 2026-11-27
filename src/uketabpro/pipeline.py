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
from .model import INSTRUMENTS, Score
from .render.lilypond import render_pdf
from .render.musicxml import write_musicxml
from .render.text import to_text
from .structure import find_repeats


@dataclass
class Options:
    instrument: str = "ukulele"
    beats_per_bar: int = 0          # 0 = detect 3/4 or 4/4
    tempo_hint: Optional[float] = None
    sensitivity: float = 0.5
    find_repeats: bool = True
    use_llm: bool = False
    api_key: Optional[str] = None
    model: str = "claude-opus-5-5"
    effort: str = "high"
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

    an, bars, extra = analyze(m.audio, inst, opts.beats_per_bar, opts.tempo_hint, opts.sensitivity, log)
    progress(0.6)
    tonic, mode = extra["key"]
    score = Score(title=opts.title or m.title, instrument_key=opts.instrument, tempo=an.tempo,
                  beats_per_bar=extra["beats_per_bar"], key=f"{tonic} {mode}", bars=bars, source=m.source)
    log(f"Key: {score.key}")

    if opts.use_llm:
        from .llm import LLMError, apply_suggestions, call_claude

        try:
            data = call_claude(score, opts.api_key, opts.model, opts.effort, log)
            stats = apply_suggestions(score, data, an.chroma, log)
            log(f"LLM review: {stats['accepted']} bar(s) corrected, {stats['rejected']} suggestion(s) rejected "
                f"by the audio check, {stats['sections']} section(s), {stats['repeats']} repeat(s).")
        except LLMError as exc:
            msg = f"LLM step skipped: {exc}"
            warnings.append(msg)
            log(msg)
    progress(0.75)

    log("Choosing strings and frets ...")
    assign_frets(score.bars, inst)
    detect_strums_and_accents([b.events for b in score.bars], extra["quantized"], an.onset_env, extra["grid"])
    if opts.find_repeats and not score.repeats:
        score.repeats = find_repeats(score.bars)
        if score.repeats:
            log(f"Found {len(score.repeats)} repeated passage(s).")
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
