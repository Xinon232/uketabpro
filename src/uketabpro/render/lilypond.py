"""PDF output: tab with full rhythm notation, engraved by LilyPond."""

from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional

from ..model import Score
from .common import bar_spans, chord_shape, printed_layout, section_at, split_duration, technique_links

LY_NAMES = ["c", "cis", "d", "ees", "e", "f", "fis", "g", "aes", "a", "bes", "b"]
LY_ROOT = {"C": "c", "C#": "cis", "D": "d", "Eb": "ees", "E": "e", "F": "f", "F#": "fis", "G": "g",
           "Ab": "aes", "A": "a", "Bb": "bes", "B": "b", "Db": "des", "Gb": "ges", "G#": "gis", "D#": "dis",
           "A#": "ais"}
LY_KIND = {"": "", "m": ":m", "7": ":7", "m7": ":m7", "maj7": ":maj7", "sus4": ":sus4", "add9": ":5.9"}
DUR = {1: "16", 2: "8", 3: "8.", 4: "4", 6: "4.", 8: "2", 12: "2.", 16: "1"}
LILYPOND_VERSION = "2.24.4"


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _pitch(p: int) -> str:
    octv = p // 12 - 4
    return LY_NAMES[p % 12] + ("'" * octv if octv > 0 else "," * (-octv))


def _perc_tok(ev, inst, dur: str) -> str:
    """Chuck: an X on every string. Knock: an X on the lowest line, marked 'knock'."""
    n = len(inst.strings)
    if ev.perc == "knock":
        p = inst.strings[0][1]
        return f"\\deadNote {_pitch(p)}{dur}\\{n}^\\markup \\tiny \\italic \"knock\""
    parts = [f"{_pitch(p)}\\{n - i}" for i, (_, p) in enumerate(inst.strings)]
    return "\\deadNotesOn <" + " ".join(parts) + ">" + dur + " \\deadNotesOff"


def _chord_tok(ev, n_strings: int, dur: str) -> str:
    items = sorted(((n.pitch, n.string, n.harmonic) for n in ev.notes), key=lambda x: x[0])
    parts = [_pitch(p) + ("\\harmonic" if h else "") + (f"\\{n_strings - s}" if s is not None else "")
             for p, s, h in items]
    if len(parts) == 1 and not items[0][2]:
        p, s, _ = items[0]
        return f"{_pitch(p)}{dur}" + (f"\\{n_strings - s}" if s is not None else "")
    return "<" + " ".join(parts) + ">" + dur + ("\\arpeggio" if ev.roll else "")


def _split_label(label: str):
    for r in sorted(LY_ROOT, key=len, reverse=True):
        if label.startswith(r):
            return r, label[len(r):]
    return None, None


def to_lilypond(score: Score) -> str:
    inst = score.instrument
    n_str = len(inst.strings)
    slots = score.slots_per_bar
    tuning = " ".join(_pitch(p) for _, p in inst.strings)

    music: List[str] = []
    chords: List[str] = []
    prev_last, prev_rest = None, True
    in_trem = False
    printed = 0
    layout = printed_layout(score)
    # a trill span needs a later note to end on; the final tremolo run gets a text mark instead
    order = [e for kind, val in layout if kind == "bar" for e in sorted(score.bars[val].events, key=lambda e: e.slot)]
    last_plain = max((k for k, e in enumerate(order) if not e.tremolo), default=-1)
    no_span = {id(e) for k, e in enumerate(order) if k > last_plain}
    tech_start, tech_stop = technique_links(score)
    for kind, val in layout:
        if kind == "repeat_start":
            music.append(f"\\repeat volta {val} {{")
            chords.append(f"\\repeat volta {val} {{")
            continue
        if kind == "repeat_end":
            if val > 2:
                music.append(f'\\textEndMark \\markup \\bold "\u00d7{val}"')
            music.append(f'}} % x{val}')
            chords.append("}")
            continue
        bar = score.bars[val]
        toks: List[str] = []
        sec = section_at(score, val)
        if sec:
            hint = f' \\normal-text \\italic \\fontsize #-2 "  {_esc(sec.note)}"' if sec.note else ""
            toks.append(f'\\sectionLabel \\markup \\concat {{ \\bold "{_esc(sec.name)}"{hint} }}')
        if bar.text:
            toks.append(f'<>^\\markup \\italic \\small "{_esc(bar.text)}"')
        spans, prev_last, prev_rest = bar_spans(bar, prev_last, slots, prev_rest)
        for sp in spans:
            single = sp.event is None or len(sp.event.notes) == 1
            segs = split_duration(sp.start, sp.length, dots=single, bar_slots=slots)
            pos = sp.start
            for j, d in enumerate(segs):
                if sp.kind == "rest":
                    toks.append(f"r{DUR[d]}")
                    pos += d
                    continue
                ev = sp.event
                if ev.perc:
                    # percussive hits are short: write the hit, then rests for the rest of the span
                    if j == 0 and not sp.tie_in:
                        hit = min(d, 4)  # a muted hit is short: at most a quarter note, then rests
                        t = _perc_tok(ev, inst, DUR[hit])
                        if ev.strum:
                            arrow = "\u2193" if ev.strum == "down" else "\u2191"
                            t += f'_\\markup \\override #\'(font-name . "DejaVu Sans") \\fontsize #-1 "{arrow}"'
                        toks.append(t)
                        toks += [f"r{DUR[r]}" for r in split_duration(pos + hit, d - hit, bar_slots=slots)]
                    else:
                        toks.append(f"r{DUR[d]}")
                    pos += d
                    continue
                t = _chord_tok(ev, n_str, DUR[d])
                first_seg = j == 0 and not sp.tie_in
                if first_seg:
                    if id(ev) in tech_stop and tech_stop[id(ev)] in ("h", "p"):
                        t += ")"
                    if id(ev) in tech_start:
                        kind_t = tech_start[id(ev)]
                        if kind_t == "sl":
                            t += "\\glissando"
                        else:
                            t += '(^\\markup \\tiny "%s"' % ("H" if kind_t == "h" else "P")
                    if ev.accent:
                        t += "->"
                    if ev.strum:
                        arrow = "↓" if ev.strum == "down" else "↑"
                        t += f'_\\markup \\override #\'(font-name . "DejaVu Sans") \\fontsize #-1 "{arrow}"'
                    if ev.tremolo and id(ev) in no_span:
                        if not in_trem:
                            t += '^\\markup \\bold \\italic "trem."'
                            in_trem = "text"
                    elif ev.tremolo and not in_trem:
                        t += "\\startTrillSpan"
                        in_trem = True
                    elif not ev.tremolo and in_trem:
                        t += "\\stopTrillSpan"
                        in_trem = False
                if j < len(segs) - 1:
                    t += "~"
                toks.append(t)
                pos += d
            # tie into the next bar if the next bar starts without a new event
        nb = val + 1
        if (nb < len(score.bars) and prev_last is not None and not prev_rest
                and (not score.bars[nb].events or score.bars[nb].events[0].slot > 0)):
            if toks and not toks[-1].startswith("r") and not prev_last.perc:
                toks[-1] += "~"
        printed += 1
        line = " ".join(toks) + " |"
        if printed % 4 == 0:
            line += " \\break"
        music.append(line)
        # chord names
        pts = list(bar.chords) + [(slots, None)]
        if not bar.chords or bar.chords[0][0] != 0:
            pts = [(0, None)] + pts
        cs = []
        for (s, lab), (e, _) in zip(pts, pts[1:]):
            if e <= s:
                continue
            root, kindc = _split_label(lab) if lab else (None, None)
            if root is None or kindc not in LY_KIND:
                cs.append(f"s16*{e - s}")
            else:
                cs.append(f"{LY_ROOT[root]}16*{e - s}{LY_KIND[kindc]}")
        chords.append(" ".join(cs))

    tonic, mode = (score.key.split() + ["major"])[:2] if score.key else ("C", "major")
    key_cmd = f"\\key {LY_ROOT.get(tonic, 'c')} \\{mode if mode in ('major', 'minor') else 'major'}"

    used = []
    for b in score.bars:
        for _, lab in b.chords:
            if lab not in used:
                used.append(lab)
    diagrams = []
    for lab in used[:8]:
        shape = chord_shape(lab, inst)
        if not shape:
            continue
        terse = "".join(("o" if f == 0 else str(f)) + ";" for f in shape)
        diagrams.append(f'\\center-column {{ \\bold "{_esc(lab)}" \\fret-diagram-terse #"{terse}" }}')
    diagram_block = ""
    if diagrams:
        diagram_block = (
            "\\markup \\override #'(fret-diagram-details . ((string-count . %d) (fret-count . 5) "
            "(finger-code . none) (dot-radius . 0.38))) \\override #'(size . 1.4)\n  \\fill-line { %s }\n"
            % (n_str, " ".join(diagrams)))
    legend_extra = []
    if score.swing:
        legend_extra.append("Swing: play pairs of 8th notes long-short (like a triplet quarter + 8th).")
    if any(e.roll for b in score.bars for e in b.events):
        legend_extra.append("Wavy line before a chord = roll it: the notes one after the other, quickly, low to high.")
    if any(n.harmonic for b in score.bars for e in b.events for n in e.notes):
        legend_extra.append("(12) = natural harmonic: touch the string right above fret 12 without pressing, pick, "
                            "then lift the finger.")
    if any(e.tech for b in score.bars for e in b.events):
        legend_extra.append("H = hammer-on, P = pull-off (sound the second note with the fretting finger, "
                            "don't pick it). Line between frets = slide.")
    remarks = "".join(f'\\markup \\fill-line {{ \\small "{_esc(r)}" }}\n' for r in legend_extra + score.notes)

    return rf'''\version "2.24.0"
#(set-global-staff-size 19)
\paper {{
  #(set-paper-size "a4")
  top-margin = 12\mm  bottom-margin = 12\mm  left-margin = 14\mm  right-margin = 14\mm
  markup-system-spacing.basic-distance = #10
  system-system-spacing.basic-distance = #21
  system-system-spacing.minimum-distance = #19
  ragged-bottom = ##t
  ragged-last = ##t
  oddFooterMarkup = \markup \fill-line {{ \tiny "{'Arranged' if score.arrangement else 'Transcribed'} with uketabpro from: {_esc(score.source)[:90]}" \tiny \fromproperty #'page:page-number-string }}
  evenFooterMarkup = \oddFooterMarkup
}}
\header {{
  title = "{_esc(score.title)}"
  subtitle = "{_esc(inst.name)}{' - arrangement: ' + _esc(score.arrangement) if score.arrangement else ''}"
  tagline = ##f
}}
\markup \vspace #0.5
{diagram_block}\markup \vspace #0.4
\markup \fill-line {{ \small "Rhythm is on the tab: beamed stems = 8ths/16ths, single stem = quarter, double stem = half, no stem = whole." }}
\markup \fill-line {{ \small "Each note rings until the next one. Tie = hold, don't re-pick. > = accent. Arrows = strum direction." }}
\markup \fill-line {{ \small "X = chuck (muted strum). trem.~~~ = tremolo (fast repeated picking of the top note)." }}
{remarks}\markup \vspace #1

music = {{
  {key_cmd}
  \time {score.beats_per_bar}/4
  \tempo {'"Swing" ' if score.swing else ''}4 = {int(round(score.tempo))}
  \override TrillSpanner.bound-details.left.text = \markup \bold \italic "trem."
  \set Timing.beamExceptions = #'()
  \set Timing.baseMoment = #(ly:make-moment 1/4)
  \set Timing.beatStructure = {",".join(["1"] * score.beats_per_bar)}
  {chr(10).join("  " + m for m in music)}
  \bar "|."
}}

chordline = \chordmode {{
  {chr(10).join("  " + c for c in chords)}
}}

\score {{
  <<
    \new ChordNames {{ \set chordChanges = ##t \chordline }}
    \new TabStaff \with {{
      stringTunings = \stringTuning <{tuning}>
      \tabFullNotation
      \override Stem.direction = #DOWN
      \override Beam.positions = #'(-6 . -6)
      \override TabNoteHead.font-series = #'bold
    }} {{ \music }}
  >>
  \layout {{
    indent = 4\mm
    \context {{ \Score
      \override NonMusicalPaperColumn.line-break-permission = ##f
      proportionalNotationDuration = #(ly:make-moment 1/24)
      \override SpacingSpanner.uniform-stretching = ##t
      \override SectionLabel.font-size = #1.5
      \override SectionLabel.padding = #1.5
    }}
  }}
}}
'''


# --------------------------------------------------------------------------- finding / installing LilyPond
def _data_dir() -> Path:
    from platformdirs import user_data_dir

    return Path(user_data_dir("uketabpro", appauthor=False))


def find_lilypond(configured: Optional[str] = None) -> Optional[str]:
    if configured and Path(configured).is_file():
        return configured
    exe = shutil.which("lilypond")
    if exe:
        return exe
    patterns = [str(_data_dir() / "lilypond" / "*" / "bin" / "lilypond*")]
    if platform.system() == "Darwin":     # apps opened from Finder do not see the Homebrew PATH
        patterns += ["/opt/homebrew/bin/lilypond", "/usr/local/bin/lilypond"]
    if platform.system() == "Windows":
        for base in filter(None, [os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                                  os.environ.get("LOCALAPPDATA")]):
            patterns += [os.path.join(base, "LilyPond*", "usr", "bin", "lilypond.exe"),
                         os.path.join(base, "lilypond*", "bin", "lilypond.exe"),
                         os.path.join(base, "Programs", "lilypond*", "bin", "lilypond.exe")]
    for pat in patterns:
        hits = [h for h in glob.glob(pat) if h.lower().endswith(("lilypond", "lilypond.exe"))]
        if hits:
            return sorted(hits)[-1]
    return None


def install_lilypond(log: Callable[[str], None] = print) -> str:
    """Download the official portable LilyPond build into the user data folder (Windows/Linux/macOS x86-64)."""
    import tarfile
    import urllib.request
    import zipfile

    system = platform.system()
    base = f"https://gitlab.com/lilypond/lilypond/-/releases/v{LILYPOND_VERSION}/downloads/"
    if system == "Windows":
        name = f"lilypond-{LILYPOND_VERSION}-mingw-x86_64.zip"
    elif system == "Linux":
        name = f"lilypond-{LILYPOND_VERSION}-linux-x86_64.tar.gz"
    elif system == "Darwin":      # Intel build; runs on Apple Silicon through Rosetta
        name = f"lilypond-{LILYPOND_VERSION}-darwin-x86_64.tar.gz"
    else:
        raise RuntimeError("Automatic LilyPond install is only available for Windows, Linux and macOS. "
                           "Get it from https://lilypond.org/download.html")
    target = _data_dir() / "lilypond"
    target.mkdir(parents=True, exist_ok=True)
    archive = target / name
    log(f"Downloading {base + name} ...")
    urllib.request.urlretrieve(base + name, archive)
    log("Unpacking ...")
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            t.extractall(target, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(target)
    archive.unlink(missing_ok=True)
    hits = [h for h in glob.glob(str(target / "*" / "bin" / "lilypond*"))
            if h.lower().endswith(("lilypond", "lilypond.exe"))]
    exe = sorted(hits)[-1] if hits else None
    if not exe:
        raise RuntimeError(f"LilyPond was unpacked to {target} but its executable was not found.")
    log(f"LilyPond installed: {exe}")
    return exe


def render_pdf(score: Score, out_base: Path, lilypond: Optional[str], log: Callable[[str], None] = print) -> Optional[Path]:
    ly_path = out_base.with_suffix(".ly")
    ly_path.write_text(to_lilypond(score), encoding="utf-8")
    exe = find_lilypond(lilypond)
    if not exe:
        log("LilyPond not found: wrote the .ly file but no PDF. Run `uketabpro setup-lilypond` "
            "(or install it from lilypond.org) to get PDFs.")
        return None
    log("Engraving PDF with LilyPond ...")
    proc = subprocess.run([exe, "-dno-point-and-click", "-o", str(out_base), str(ly_path)],
                          capture_output=True, text=True, cwd=str(out_base.parent))
    pdf = out_base.with_suffix(".pdf")
    if proc.returncode != 0 or not pdf.exists():
        log("LilyPond failed:\n" + (proc.stderr or proc.stdout)[-1500:])
        return None
    return pdf
