"""Timing helpers shared by the PDF (LilyPond), MusicXML and text renderers."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..model import Bar, Event, Instrument, Score

# note values in 16ths -> name
VALUE_NAMES = {1: "16th", 2: "eighth", 3: "eighth.", 4: "quarter", 6: "quarter.", 8: "half", 12: "half.", 16: "whole"}


def split_duration(pos: int, length: int, dots: bool = True, bar_slots: int = 16) -> List[int]:
    """Split a duration (in 16ths) starting at `pos` into note values that respect the beat."""
    out = []
    while length > 0:
        if pos % 4 == 0:
            d = 1
            for cand in (16, 12, 8, 6, 4, 3, 2, 1):
                if cand > length:
                    continue
                if not dots and cand in (12, 6, 3):
                    continue
                if cand == 16 and pos != 0:
                    continue
                if cand == 12 and pos not in (0, 4):
                    continue
                if cand in (8, 6) and pos % 8 != 0:
                    continue
                if pos + cand > bar_slots:
                    continue
                d = cand
                break
        else:
            room = 4 - pos % 4
            d = min(length, room)
            if d == 3 and (pos % 4 != 1 or not dots):
                d = 2
            if d == 2 and pos % 2 != 0:
                d = 1
        out.append(d)
        pos += d
        length -= d
    return out


@dataclass
class Span:
    kind: str                 # "note" or "rest"
    start: int                # slot in bar
    length: int               # slots
    event: Optional[Event]    # the event sounding (None for rests)
    tie_in: bool = False      # continues a note from the previous bar


def bar_spans(bar: Bar, prev_last: Optional[Event], slots: int, prev_rest: bool) -> Tuple[List[Span], Optional[Event], bool]:
    """Turn a bar's events into consecutive note/rest spans covering the whole bar.

    Each event lasts until the next event, unless it has `rest_after`. Returns (spans, last sounding
    event, whether the bar ends in a rest).
    """
    spans: List[Span] = []
    evs = sorted(bar.events, key=lambda e: e.slot)
    first = evs[0].slot if evs else slots
    if first > 0:
        if prev_last is not None and not prev_rest:
            spans.append(Span("note", 0, first, prev_last, tie_in=True))
        else:
            spans.append(Span("rest", 0, first, None))
    ends_in_rest = False
    for i, e in enumerate(evs):
        nxt = evs[i + 1].slot if i + 1 < len(evs) else slots
        stop = nxt
        if e.rest_after is not None and e.slot < e.rest_after < nxt:
            stop = e.rest_after
        spans.append(Span("note", e.slot, stop - e.slot, e))
        if stop < nxt:
            spans.append(Span("rest", stop, nxt - stop, None))
            if nxt == slots:
                ends_in_rest = True
    if not evs:
        ends_in_rest = prev_rest or prev_last is None
        if ends_in_rest:
            spans = [Span("rest", 0, slots, None)]
    last = evs[-1] if evs else prev_last
    return spans, last, ends_in_rest


def printed_layout(score: Score) -> List[Tuple[str, int]]:
    """Sequence of ('bar', index) / ('repeat_start', times) / ('repeat_end', times) items.

    Bars covered by a repeat are printed once inside repeat signs.
    """
    reps = sorted(score.repeats, key=lambda r: r.start_bar)
    out: List[Tuple[str, int]] = []
    i = 0
    n = len(score.bars)
    while i < n:
        r = next((r for r in reps if r.start_bar == i and r.times >= 2 and r.length >= 1), None)
        if r:
            out.append(("repeat_start", r.times))
            for k in range(r.start_bar, min(n, r.start_bar + r.length)):
                out.append(("bar", k))
            out.append(("repeat_end", r.times))
            i = r.start_bar + r.length * r.times
        else:
            out.append(("bar", i))
            i += 1
    return out


def section_at(score: Score, bar_index: int):
    for s in score.sections:
        if s.start_bar == bar_index:
            return s
    return None


def chord_shape(label: str, inst: Instrument, max_fret: int = 7) -> Optional[Tuple[int, ...]]:
    """Find an easy fingering (fret per string, from string 4 to 1) for a chord label."""
    from ..analysis import CHORD_TYPES, ROOTS

    label = {"Db": "C#", "Gb": "F#", "G#": "Ab", "D#": "Eb", "A#": "Bb"}.get(label[:2], label[:2]) + label[2:] \
        if label[1:2] in ("b", "#") else label
    root = None
    for r in sorted(ROOTS, key=len, reverse=True):
        if label.startswith(r):
            root, kind = r, label[len(r):]
            break
    if root is None or kind not in CHORD_TYPES:
        return None
    r = ROOTS.index(root)
    tones = {(r + i) % 12 for i in CHORD_TYPES[kind]}
    essential = {r % 12, (r + CHORD_TYPES[kind][1]) % 12}
    if len(CHORD_TYPES[kind]) == 4:
        essential.add((r + CHORD_TYPES[kind][3]) % 12)
    opens = [p for _, p in inst.strings]
    options = []
    for o in opens:
        options.append([f for f in range(0, max_fret + 1) if (o + f) % 12 in tones])
    best, best_cost = None, 1e9
    for combo in itertools.product(*options):
        pcs = {(o + f) % 12 for o, f in zip(opens, combo)}
        if not essential <= pcs:
            continue
        fretted = [f for f in combo if f > 0]
        span = (max(fretted) - min(fretted)) if fretted else 0
        if span > 3:
            continue
        missing = len(tones - pcs)
        cost = span * 1.2 + sum(combo) * 0.25 + (min(fretted) if fretted else 0) * 0.6 + missing * 1.5
        if cost < best_cost:
            best, best_cost = combo, cost
    return best


def technique_links(score: Score):
    """Hammer-ons, pull-offs and slides in printed order: {id(source event): tech}, {id(target event): tech}."""
    order = [e for kind, val in printed_layout(score) if kind == "bar"
             for e in sorted(score.bars[val].events, key=lambda e: e.slot)]
    starts, stops = {}, {}
    for a, b in zip(order, order[1:]):
        if b.tech and a.notes and b.notes:
            starts[id(a)] = b.tech
            stops[id(b)] = b.tech
    return starts, stops
