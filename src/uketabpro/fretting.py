"""Choose a string and fret for every note so the whole piece is comfortable to play.

Each event (notes played together) gets a set of candidate fingerings: every way of putting its notes on
different strings. A Viterbi pass then picks the sequence of fingerings with the lowest total cost, where
cost = stretch inside a shape + preference for low positions + hand movement between shapes.
"""

from __future__ import annotations

import itertools
from typing import List, Optional, Sequence, Tuple

from .model import Bar, Event, Instrument

Fingering = Tuple[Tuple[int, int], ...]  # per note (in event.notes order): (string index, fret)


def _candidates(pitches: Sequence[int], inst: Instrument, max_span: int = 5) -> List[Fingering]:
    opens = [p for _, p in inst.strings]
    n_str = len(opens)
    out = []
    for strings in itertools.permutations(range(n_str), len(pitches)):
        frets = [p - opens[s] for p, s in zip(pitches, strings)]
        if any(f < 0 or f > inst.max_fret for f in frets):
            continue
        fretted = [f for f in frets if f > 0]
        if fretted and max(fretted) - min(fretted) > max_span:
            continue
        out.append(tuple(zip(strings, frets)))
    return out


def _position(fg: Fingering) -> Optional[float]:
    fretted = [f for _, f in fg if f > 0]
    if not fretted:
        return None
    return min(fretted)


def _shape_cost(fg: Fingering) -> float:
    fretted = [f for _, f in fg if f > 0]
    cost = 0.0
    if fretted:
        span = max(fretted) - min(fretted)
        cost += 0.6 * max(0, span - 2) ** 2
        cost += 0.12 * min(fretted)          # prefer lower positions
        cost += 0.05 * len(fretted)
    cost -= 0.1 * sum(1 for _, f in fg if f == 0)  # open strings are easy
    return cost


def _move_cost(a: Fingering, b: Fingering, pos_a: Optional[float], pos_b: Optional[float],
               pa: Sequence[int], pb: Sequence[int]) -> float:
    cost = 0.0
    if pos_a is not None and pos_b is not None:
        d = abs(pos_a - pos_b)
        cost += 0.35 * d + (1.5 if d > 4 else 0.0)
    # a pitch that is held/repeated should stay on the same string
    sa = {p: s for p, (s, _) in zip(pa, a)}
    for p, (s, _) in zip(pb, b):
        if p in sa and sa[p] != s:
            cost += 0.8
    return cost


def _playable_pitches(ev: Event, inst: Instrument) -> List[int]:
    """Reduce an event to a set of pitches that has at least one fingering."""
    notes = sorted(ev.notes, key=lambda n: -n.amp)
    keep = []
    for n in notes:
        p = n.pitch
        while p < inst.lowest:
            p += 12
        while p > inst.highest:
            p -= 12
        trial = keep + [p]
        if len(set(trial)) == len(trial) and _candidates(trial, inst):
            keep.append(p)
            n.pitch = p
        else:
            n.pitch = -1
    ev.notes = [n for n in ev.notes if n.pitch >= 0]
    return [n.pitch for n in ev.notes]


def assign_frets(bars: List[Bar], inst: Instrument) -> None:
    events: List[Event] = [e for b in bars for e in b.events if e.notes]  # chucks/knocks have no frets
    if not events:
        return
    cand: List[List[Fingering]] = []
    pitch_lists: List[List[int]] = []
    for ev in events:
        if all(n.string is not None and n.fret is not None for n in ev.notes):
            # already fingered (chord shapes of an arrangement): keep, but let neighbours move around it
            pitch_lists.append([n.pitch for n in ev.notes])
            cand.append([tuple((n.string, n.fret) for n in ev.notes)])
            continue
        pitches = _playable_pitches(ev, inst)
        pitch_lists.append(pitches)
        cand.append(_candidates(pitches, inst) or [tuple()])

    # Viterbi
    cost = [[_shape_cost(f) for f in cand[0]]]
    back: List[List[int]] = [[-1] * len(cand[0])]
    last_pos = [[_position(f) for f in cand[0]]]
    for i in range(1, len(events)):
        row_cost, row_back, row_pos = [], [], []
        for fb in cand[i]:
            pb = _position(fb)
            best, arg = float("inf"), 0
            for j, fa in enumerate(cand[i - 1]):
                pa = last_pos[i - 1][j]
                c = cost[i - 1][j] + _move_cost(fa, fb, pa, pb, pitch_lists[i - 1], pitch_lists[i])
                if c < best:
                    best, arg = c, j
            row_cost.append(best + _shape_cost(fb))
            row_back.append(arg)
            # an all-open shape lets the hand stay where it was
            row_pos.append(pb if pb is not None else last_pos[i - 1][arg])
        cost.append(row_cost)
        back.append(row_back)
        last_pos.append(row_pos)

    k = min(range(len(cost[-1])), key=lambda j: cost[-1][j])
    choice = [0] * len(events)
    for i in range(len(events) - 1, -1, -1):
        choice[i] = k
        k = back[i][k]
    for ev, cands, ci in zip(events, cand, choice):
        fg = cands[ci]
        for n, (s, f) in zip(ev.notes, fg):
            n.string, n.fret = s, f
