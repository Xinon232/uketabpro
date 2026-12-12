"""MusicXML output (tab staff with rhythm) for MuseScore, TuxGuitar, Guitar Pro and others."""

from __future__ import annotations

from pathlib import Path
from typing import List
from xml.sax.saxutils import escape

from ..model import Score
from .common import bar_spans, printed_layout, section_at, split_duration, technique_links

STEPS = [("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("A", -1), ("A", 0),
         ("B", -1), ("B", 0)]
TYPES = {1: ("16th", 0), 2: ("eighth", 0), 3: ("eighth", 1), 4: ("quarter", 0), 6: ("quarter", 1),
         8: ("half", 0), 12: ("half", 1), 16: ("whole", 0)}
KINDS = {"": "major", "m": "minor", "7": "dominant", "m7": "minor-seventh", "maj7": "major-seventh",
         "sus4": "suspended-fourth", "add9": "major"}
ROOT_ALTER = {"C": ("C", 0), "C#": ("C", 1), "D": ("D", 0), "Eb": ("E", -1), "E": ("E", 0), "F": ("F", 0),
              "F#": ("F", 1), "G": ("G", 0), "Ab": ("A", -1), "A": ("A", 0), "Bb": ("B", -1), "B": ("B", 0),
              "Db": ("D", -1), "Gb": ("G", -1), "G#": ("G", 1), "D#": ("D", 1), "A#": ("A", 1)}
FIFTHS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "F": -1, "Bb": -2, "Eb": -3, "Ab": -4,
          "C#": 7, "Db": -5, "Gb": -6}


def _key_fifths(key: str) -> int:
    parts = (key or "C major").split()
    tonic, mode = parts[0], parts[1] if len(parts) > 1 else "major"
    if mode == "minor":
        rel = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        tonic = {"Db": "C#", "Gb": "F#", "G#": "Ab", "D#": "Eb", "A#": "Bb"}.get(tonic, tonic)
        i = rel.index(tonic) if tonic in rel else 0
        tonic = rel[(i + 3) % 12]
    return FIFTHS.get(tonic, 0)


def _harmony(label: str) -> str:
    for r in sorted(ROOT_ALTER, key=len, reverse=True):
        if label.startswith(r) and label[len(r):] in KINDS:
            step, alter = ROOT_ALTER[r]
            alt = f"<root-alter>{alter}</root-alter>" if alter else ""
            return (f"<harmony><root><root-step>{step}</root-step>{alt}</root>"
                    f"<kind>{KINDS[label[len(r):]]}</kind>"
                    + ("<degree><degree-value>9</degree-value><degree-alter>0</degree-alter>"
                       "<degree-type>add</degree-type></degree>" if label[len(r):] == "add9" else "")
                    + "</harmony>")
    return ""


def to_musicxml(score: Score) -> str:
    inst = score.instrument
    n_str = len(inst.strings)
    slots = score.slots_per_bar
    parts: List[str] = []
    prev_last, prev_rest = None, True
    measure_no = 0
    layout = printed_layout(score)
    tech_start, tech_stop = technique_links(score)
    pending_repeat_start = None
    for k, (kind, val) in enumerate(layout):
        if kind == "repeat_start":
            pending_repeat_start = val
            continue
        if kind == "repeat_end":
            continue
        bar = score.bars[val]
        measure_no += 1
        out = [f'<measure number="{measure_no}">']
        if measure_no == 1:
            tuning = "".join(
                f'<staff-tuning line="{i + 1}"><tuning-step>{STEPS[p % 12][0]}</tuning-step>'
                + (f"<tuning-alter>{STEPS[p % 12][1]}</tuning-alter>" if STEPS[p % 12][1] else "")
                + f"<tuning-octave>{p // 12 - 1}</tuning-octave></staff-tuning>"
                for i, (_, p) in enumerate(inst.strings))
            out.append(
                "<attributes><divisions>4</divisions>"
                f"<key><fifths>{_key_fifths(score.key)}</fifths></key>"
                f"<time><beats>{score.beats_per_bar}</beats><beat-type>4</beat-type></time>"
                "<clef><sign>TAB</sign><line>5</line></clef>"
                f"<staff-details><staff-lines>{n_str}</staff-lines>{tuning}</staff-details></attributes>")
            out.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                       f'<per-minute>{int(round(score.tempo))}</per-minute></metronome></direction-type>'
                       f'<sound tempo="{int(round(score.tempo))}"/></direction>')
            if score.swing:
                out.append('<direction placement="above"><direction-type><words>Swing</words></direction-type>'
                           '<sound><swing><first>2</first><second>1</second><swing-type>eighth</swing-type>'
                           '</swing></sound></direction>')
        if pending_repeat_start:
            out.append('<barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>')
            pending_repeat_start = None
        sec = section_at(score, val)
        if sec:
            out.append(f'<direction placement="above"><direction-type><rehearsal>{escape(sec.name)}</rehearsal>'
                       f'</direction-type></direction>')
        if bar.text:
            out.append(f'<direction placement="above"><direction-type><words font-style="italic">'
                       f'{escape(bar.text)}</words></direction-type></direction>')
        chord_at = dict(bar.chords)
        spans, prev_last, prev_rest = bar_spans(bar, prev_last, slots, prev_rest)
        next_is_tie = (val + 1 < len(score.bars) and prev_last is not None and not prev_rest
                       and not prev_last.perc
                       and (not score.bars[val + 1].events or score.bars[val + 1].events[0].slot > 0))
        for si, sp in enumerate(spans):
            segs = split_duration(sp.start, sp.length, dots=True, bar_slots=slots)
            pos = sp.start
            for j, d in enumerate(segs):
                for cs in sorted(list(chord_at)):
                    if cs <= pos:
                        out.append(_harmony(chord_at.pop(cs)))
                typ, dots = TYPES[d]
                dot_xml = "<dot/>" * dots
                if sp.kind == "rest":
                    out.append(f"<note><rest/><duration>{d}</duration><type>{typ}</type>{dot_xml}</note>")
                    pos += d
                    continue
                ev = sp.event
                if ev.perc:
                    # chuck: X notehead on every string; knock: X on the lowest string with a "knock" text
                    if j == 0 and not sp.tie_in:
                        hit = min(d, 4)  # a muted hit is short: at most a quarter note, then rests
                        rest_after = split_duration(pos + hit, d - hit, bar_slots=slots)
                        d = hit
                        typ, dots = TYPES[d]
                        dot_xml = "<dot/>" * dots
                        if ev.perc == "knock":
                            out.append('<direction placement="above"><direction-type><words>knock</words>'
                                       '</direction-type></direction>')
                        strings = inst.strings[:1] if ev.perc == "knock" else inst.strings
                        for ni, (_, p) in enumerate(strings):
                            step, alter = STEPS[p % 12]
                            idx = inst.strings.index((_, p))
                            out.append(
                                "<note>" + ("<chord/>" if ni > 0 else "")
                                + f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "")
                                + f"<octave>{p // 12 - 1}</octave></pitch>"
                                + f"<duration>{d}</duration><type>{typ}</type>{dot_xml}<notehead>x</notehead>"
                                + f"<notations><technical><string>{n_str - idx}</string><fret>0</fret>"
                                + "</technical></notations></note>")
                        for r in rest_after:
                            rt, rd = TYPES[r]
                            out.append(f"<note><rest/><duration>{r}</duration><type>{rt}</type>{'<dot/>' * rd}</note>")
                        d = hit + sum(rest_after)
                    else:
                        out.append(f"<note><rest/><duration>{d}</duration><type>{typ}</type>{dot_xml}</note>")
                    pos += d
                    continue
                tie_start = j < len(segs) - 1 or (si == len(spans) - 1 and j == len(segs) - 1 and next_is_tie)
                tie_stop = j > 0 or sp.tie_in
                for ni, n in enumerate(sorted(ev.notes, key=lambda n: n.pitch)):
                    step, alter = STEPS[n.pitch % 12]
                    ties = (('<tie type="stop"/>' if tie_stop else "") + ('<tie type="start"/>' if tie_start else ""))
                    tied = (('<tied type="stop"/>' if tie_stop else "") + ('<tied type="start"/>' if tie_start else ""))
                    tech = ""
                    if n.string is not None:
                        extra = ""
                        if j == 0 and not sp.tie_in:
                            names = {"h": "hammer-on", "p": "pull-off"}
                            if id(ev) in tech_stop and tech_stop[id(ev)] in names:
                                nm = names[tech_stop[id(ev)]]
                                extra += f'<{nm} type="stop"/>'
                            if id(ev) in tech_start and tech_start[id(ev)] in names:
                                nm = names[tech_start[id(ev)]]
                                extra += f'<{nm} type="start">{"H" if nm == "hammer-on" else "P"}</{nm}>'
                        harm = "<harmonic><natural/></harmonic>" if n.harmonic else ""
                        tech = (f"<technical>{harm}<string>{n_str - n.string}</string><fret>{n.fret}</fret>{extra}"
                                "</technical>")
                    if j == 0 and not sp.tie_in and id(ev) in tech_stop and tech_stop[id(ev)] == "sl":
                        tech = '<slide type="stop"/>' + tech
                    if id(ev) in tech_start and tech_start[id(ev)] == "sl" and j == len(segs) - 1:
                        tech = '<slide type="start"/>' + tech
                    orn = ""
                    if ev.tremolo and j == 0 and not sp.tie_in:
                        orn = '<ornaments><tremolo type="single">3</tremolo></ornaments>'
                    art = "<articulations><accent/></articulations>" if ev.accent and j == 0 and not sp.tie_in else ""
                    if ev.roll and j == 0 and not sp.tie_in and len(ev.notes) > 1:
                        art = "<arpeggiate/>" + art
                    out.append(
                        "<note>" + ("<chord/>" if ni > 0 else "")
                        + f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "")
                        + f"<octave>{n.pitch // 12 - 1}</octave></pitch>"
                        + f"<duration>{d}</duration>{ties}<type>{typ}</type>{dot_xml}"
                        + f"<notations>{tied}{tech}{orn}{art}</notations></note>")
                pos += d
        nxt = layout[k + 1] if k + 1 < len(layout) else None
        if nxt and nxt[0] == "repeat_end":
            out.append(f'<barline location="right"><bar-style>light-heavy</bar-style>'
                       f'<repeat direction="backward" times="{nxt[1]}"/></barline>')
        elif nxt is None:
            out.append('<barline location="right"><bar-style>light-heavy</bar-style></barline>')
        out.append("</measure>")
        parts.append("".join(out))

    return ('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n'
            '<score-partwise version="4.0">'
            f"<work><work-title>{escape(score.title)}</work-title></work>"
            "<identification><encoding><software>uketabpro</software></encoding></identification>"
            f'<part-list><score-part id="P1"><part-name>{escape(inst.name)}</part-name></score-part></part-list>'
            '<part id="P1">' + "\n".join(parts) + "</part></score-partwise>\n")


def write_musicxml(score: Score, path: Path) -> Path:
    path.write_text(to_musicxml(score), encoding="utf-8")
    return path
