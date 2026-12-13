"""Arrange any music for ukulele.

Ukulele recordings are *transcribed* (see analysis.py). Other music - a band, a piano, a singer - has to be
*arranged*: this module finds the melody and the chords of the recording, moves them into a key and range
that suit the ukulele, and writes one of three versions:

* "chords"      - chord shapes with a strum pattern taken from the song's own rhythm,
* "melody"      - the tune as single notes,
* "chordmelody" - the tune with chord shapes on beat 1 and chord changes (simple),
* "fingerstyle" - the tune on top of a picked accompaniment: bass, arpeggios, fills (see fingerstyle.py).
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .analysis import (CHORD_TYPES, HOP, ROOTS, RawNote, beat_grid, build_bars, detect_key, detect_notes,
                       detect_swing, swing_grid,
                       find_downbeats, label_chords, quantize, refine_key)
from .media import SAMPLE_RATE
from .model import STYLES, ArrangeExtras, Bar, Event, Instrument, Note
WIDE = Instrument("Any instrument", [("low", 28)], max_fret=68)   # MIDI 28..96 for note detection
MEL_LO, MEL_HI = 55, 88      # where a lead melody (voice, lead instrument) usually lies


# --------------------------------------------------------------------------- melody
def extract_melody(act: Dict[str, np.ndarray], fps: float, lo: int = MEL_LO, hi: int = MEL_HI,
                   jump_cost: float = 0.12, on_thresh: float = 0.25, min_margin: float = 0.08,
                   change_cost: float = 1.0, min_note: float = 0.15, split_joined: bool = True) -> List[RawNote]:
    """Track the lead line through the note-activation matrix (Viterbi over pitch + silence).

    Prefers the highest strong voice (the melody usually sits on top), smooth motion and longer notes;
    repeated notes are split where the onset activation shows a new attack. Notes that do not stand out
    from the accompaniment (when nobody sings, the tracker would follow the top note of the chords) are dropped.
    """
    note = act["note"][:, lo - 21:hi - 21 + 1]
    onset = act["onset"][:, lo - 21:hi - 21 + 1]
    n_frames, n_p = note.shape
    pitches = np.arange(lo, hi + 1)
    # emission: activation, with a mild preference for higher pitches (melody on top of the accompaniment)
    height = (pitches - lo) / max(1, hi - lo)
    emit = np.log(np.clip(note, 1e-4, 1)) + 0.6 * height
    sil = np.full(n_frames, np.log(on_thresh))       # silence wins when nothing is clearly sounding
    states = n_p + 1
    jump = jump_cost * np.abs(pitches[:, None] - pitches[None, :])
    trans = np.zeros((states, states))
    trans[:n_p, :n_p] = -jump - change_cost * (1 - np.eye(n_p))   # every pitch change costs something
    trans[:n_p, n_p] = -1.0
    trans[n_p, :n_p] = -1.0
    score = np.concatenate([emit[0], [sil[0]]])
    back = np.zeros((n_frames, states), dtype=np.int32)
    for f in range(1, n_frames):
        cand = score[:, None] + trans
        back[f] = np.argmax(cand, axis=0)
        score = cand[back[f], np.arange(states)] + np.concatenate([emit[f], [sil[f]]])
    path = np.zeros(n_frames, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for f in range(n_frames - 1, 0, -1):
        path[f - 1] = back[f, path[f]]
    # frames -> notes
    notes: List[RawNote] = []
    margins: List[float] = []
    f = 0
    min_len = int(0.08 * fps)
    while f < n_frames:
        s = path[f]
        if s == n_p:
            f += 1
            continue
        g = f
        while g + 1 < n_frames and path[g + 1] == s:
            g += 1
        # split at new attacks of the same pitch (repeated notes)
        cuts = [f]
        for k in range(f + min_len, g - min_len):
            if onset[k, s] > 0.5 and onset[k, s] >= onset[max(0, k - 2):k + 3, s].max():
                # a real re-attack: the sound dips just before it (a held note with vibrato does not)
                seg_level = np.median(note[f:g + 1, s])
                dip = note[max(f, k - 4):k + 1, s].min() < 0.6 * seg_level
                # a sharp new attack (the onset rises from almost nothing) also counts when the sound hardly
                # dips: singers often join repeated notes without a gap
                sharp = split_joined and onset[k, s] > 0.75 and onset[max(f, k - 8):k - 1, s].min() < 0.15 and \
                    note[max(f, k - 4):k + 1, s].min() < 0.92 * seg_level
                if k - cuts[-1] >= min_len and (dip or sharp):
                    cuts.append(k)
        cuts.append(g + 1)
        for a, z in zip(cuts[:-1], cuts[1:]):
            if z - a >= min_len:
                notes.append(RawNote(a / fps, z / fps, int(pitches[s]), float(note[a:z, s].mean())))
                margins.append(_lead_margin(act["note"], a, z, int(pitches[s])))
        f = g + 1
    if min_note > 0:
        notes, margins = _merge_fragments(notes, margins, min_note)
    # judge lead presence over stretches of notes, not single notes (a sung note can be masked for a moment)
    keep = []
    for i, x in enumerate(notes):
        near = margins[max(0, i - 4):i + 5]
        if np.median(near) >= min_margin:
            keep.append(x)
    return keep


def _merge_fragments(notes: List[RawNote], margins: List[float], min_note: float):
    """Absorb very short notes (slides and wobbles between sung notes) into a neighbour a step or two away."""
    notes, margins = list(notes), list(margins)
    changed = True
    while changed:
        changed = False
        for i, x in enumerate(notes):
            if x.end - x.start >= min_note:
                continue
            best = None
            for j in (i - 1, i + 1):
                if 0 <= j < len(notes):
                    y = notes[j]
                    gap = x.start - y.end if j < i else y.start - x.end
                    if gap < 0.06 and abs(y.pitch - x.pitch) <= 2:
                        if best is None or (y.end - y.start) > (notes[best].end - notes[best].start):
                            best = j
            if best is not None:
                y = notes[best]
                notes[best] = RawNote(min(x.start, y.start), max(x.end, y.end), y.pitch, y.amp)
            elif x.end - x.start >= 0.1:
                continue                      # a short note on its own (a quick syllable) stays
            del notes[i], margins[i]
            changed = True
            break
    return notes, margins


def _lead_margin(note_act: np.ndarray, a: int, z: int, pitch: int) -> float:
    """How much louder a note is than the strongest notes below it (accompaniment)."""
    own = note_act[a:z, pitch - 21].mean()
    below = note_act[a:z, 12:max(13, pitch - 22)]
    if below.shape[1] < 3:
        return float(own)
    return float(own - np.sort(below, axis=1)[:, -3:].mean())


def accompaniment_chroma(act: Dict[str, np.ndarray], fps: float, melody: List[RawNote], n_frames: int) -> np.ndarray:
    """12 x n_frames pitch-class profile (HOP frames) of everything except the melody notes."""
    note = act["note"].copy()
    for m in melody:
        a, z = int(m.start * fps), int(m.end * fps) + 2
        note[a:z, m.pitch - 21] = 0
    note = np.where(note > 0.15, note, 0)
    pc = np.zeros((12, note.shape[0]))
    for k in range(88):
        pc[(k + 21) % 12] += note[:, k]
    src_t = np.arange(note.shape[0]) / fps
    dst_t = np.arange(n_frames) * HOP / SAMPLE_RATE
    out = np.stack([np.interp(dst_t, src_t, row) for row in pc])
    mx = out.max(axis=0, keepdims=True)
    return out / np.where(mx > 0, mx, 1)


def quantize_eighths(notes: List[RawNote], grid, slots: int) -> Dict[Tuple[int, int], List[RawNote]]:
    """Snap notes to the nearest 8th (as 16th-slot numbers). Sung rhythms are loose; 16ths would make the
    sheet full of dotted values and ties that nobody sang on purpose."""
    starts = np.array([t0 for t0, _ in grid])
    out: Dict[Tuple[int, int], List[RawNote]] = {}
    for x in notes:
        b = int(np.searchsorted(starts, x.start + 1e-6) - 1)
        if b < 0:
            continue
        t0, times = grid[b]
        nxt = grid[b + 1][0] if b + 1 < len(grid) else t0 + (times[1] - times[0]) * slots
        cand = list(times[::2]) + [nxt]
        k = int(np.argmin([abs(x.start - c) for c in cand]))
        bb, slot = (b + 1, 0) if k == len(cand) - 1 else (b, 2 * k)
        if bb < len(grid):
            out.setdefault((bb, slot), []).append(x)
    return out


# --------------------------------------------------------------------------- key / range for ukulele
def _shape_cost(label: str, inst: Instrument) -> float:
    """How hard a chord is to play: fingers needed, barres, stretches and high positions."""
    from .render.common import chord_shape

    shape = chord_shape(label, inst)
    if shape is None:
        return 6.0
    fretted = [f for f in shape if f > 0]
    if not fretted:
        return 0.0
    lowest = min(fretted)
    barre = fretted.count(lowest) >= 2 and len(fretted) == 4      # e.g. Bb 3211: index finger across
    span = max(fretted) - lowest
    return (0.6 * len(fretted) + 1.5 * barre + 1.5 * max(0, span - 2) + (1.5 if lowest > 3 else 0)
            + 0.1 * sum(fretted))


def transpose_label(label: str, semis: int) -> str:
    for r in sorted(ROOTS, key=len, reverse=True):
        if label.startswith(r):
            return ROOTS[(ROOTS.index(r) + semis) % 12] + label[len(r):]
    return label


def choose_transposition(melody: List[int], chords: List[str], inst: Instrument, style: str,
                         shifts=range(-6, 7)) -> Tuple[int, int]:
    """Return (semitone shift of the key, extra octave shift of the melody) that suits the ukulele best,
    trying the key shifts in `shifts` (arrangements pass (0,): the song's key is always kept).

    `chords` has one entry per chord played, so the song's main chords weigh most. A few melody notes outside
    the fretboard are acceptable (they are moved by an octave), most of the tune should fit.
    """
    from collections import Counter

    lo, hi = inst.lowest, min(inst.highest, max(p for _, p in inst.strings) + 12)
    counts = Counter(chords)
    total = max(1, sum(counts.values()))
    best, best_cost = (0, 0), 1e9
    for semis in shifts:
        chord_cost = sum(n * _shape_cost(transpose_label(c, semis), inst) for c, n in counts.items()) / total
        for octv in (-24, -12, 0, 12):
            if style == "chords":
                range_cost = 0.0
                if octv:
                    continue
            else:
                ps = [p + semis + octv for p in melody]
                if not ps:
                    range_cost = 0.0
                else:
                    out = sum(1 for p in ps if p < lo or p > hi) / len(ps)
                    range_cost = 6 * out + 0.04 * abs(np.median(ps) - (lo + hi) / 2)
            cost = chord_cost + range_cost + 0.1 * abs(semis)
            if cost < best_cost:
                best, best_cost = (semis, octv), cost
    return best


# --------------------------------------------------------------------------- voicings
def _chord_tones(label: str) -> List[int]:
    for r in sorted(ROOTS, key=len, reverse=True):
        if label.startswith(r) and label[len(r):] in CHORD_TYPES:
            root = ROOTS.index(r)
            return [(root + i) % 12 for i in CHORD_TYPES[label[len(r):]]]
    return []


def shape_notes(label: str, inst: Instrument) -> List[Note]:
    from .render.common import chord_shape

    shape = chord_shape(label, inst)
    if not shape:
        return []
    return [Note(pitch=p + f, string=i, fret=f, amp=0.6) for i, ((_, p), f) in enumerate(zip(inst.strings, shape))]


def melody_voicing(top: int, label: str, inst: Instrument, max_span: int = 4) -> List[Note]:
    """A chord shape with `top` as its highest note and chord tones below it (2-4 notes)."""
    tones = set(_chord_tones(label))
    opens = [p for _, p in inst.strings]
    best, best_cost = None, 1e9
    for frets in itertools.product(*[[None] + list(range(0, 13)) for _ in opens]):
        notes = [(i, f, opens[i] + f) for i, f in enumerate(frets) if f is not None]
        if len(notes) < 2:
            continue
        ps = [p for _, _, p in notes]
        if max(ps) != top or ps.count(top) > 1 or any(p > top for p in ps):
            continue
        if any(p % 12 not in tones for p in ps if p != top):
            continue
        fretted = [f for _, f, _ in notes if f > 0]
        span = (max(fretted) - min(fretted)) if fretted else 0
        if span > max_span:
            continue
        cost = span + 0.15 * sum(fretted) - 0.8 * len(notes) + (0 if (top % 12) in tones else 0.5)
        if cost < best_cost:
            best, best_cost = notes, cost
    if best is None:
        return [Note(pitch=top, amp=0.7)]
    return [Note(pitch=p, string=i, fret=f, amp=0.6 if p != top else 0.7) for i, f, p in best]


# --------------------------------------------------------------------------- strum pattern
def strum_pattern(onset_env: np.ndarray, grid, slots: int) -> List[int]:
    """8th-note positions (slots) where the song's accompaniment usually plays, from onset strength."""
    acc = np.zeros(slots)
    for t0, times in grid:
        for s in range(0, slots, 2):
            f = min(len(onset_env) - 1, int(times[s] * SAMPLE_RATE / HOP))
            acc[s] += onset_env[max(0, f - 1):f + 2].max()
    if acc.max() <= 0:
        return list(range(0, slots, 4))
    acc /= acc.max()
    pattern = [s for s in range(0, slots, 2) if acc[s] >= 0.55 or s % 4 == 0]
    return pattern


# --------------------------------------------------------------------------- textures
def choose_textures(audio: np.ndarray, grid, tempo: float, first_melody_bar: int = 0,
                    min_run: int = 4) -> List[str]:
    """Per bar: "sparse" (held chords) in the quiet parts of the song, "strum" in the loudest, else "pick".

    Loudness is compared within the song, smoothed over a few bars and kept for at least `min_run` bars,
    so the texture changes with the song's sections and not from bar to bar.
    """
    n = len(grid)
    if n == 0:
        return []
    loud = np.zeros(n)
    for b, (t0, times) in enumerate(grid):
        t1 = grid[b + 1][0] if b + 1 < n else t0 + (times[-1] - times[0]) * 16 / 15
        seg = audio[int(t0 * SAMPLE_RATE):int(t1 * SAMPLE_RATE)]
        loud[b] = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    db = 20 * np.log10(loud + 1e-6)
    sm = np.array([np.median(db[max(0, b - 2):b + 3]) for b in range(n)])
    if n < 8 or sm.max() - sm.min() < 3.0:            # (nearly) the same loudness all through
        return ["pick"] * n
    lo, hi = np.percentile(sm, 25), np.percentile(sm, 80)
    tex = ["sparse" if v <= lo else "strum" if (v >= hi and tempo >= 80) else "pick" for v in sm]
    for b in range(min(first_melody_bar, n)):          # intro: picked
        tex[b] = "pick"
    # no short runs: merge them into the texture before
    b = 0
    while b < n:
        z = b
        while z + 1 < n and tex[z + 1] == tex[b]:
            z += 1
        if z - b + 1 < min_run and b > 0:
            for k in range(b, z + 1):
                tex[k] = tex[b - 1]
        b = z + 1
    return tex


def has_backbeat(onset_env: np.ndarray, grid, beats_per_bar: int) -> bool:
    """Drums hitting beats 2 and 4 harder than 1 and 3 (snare backbeat) -> chucks fit the strummed parts."""
    if beats_per_bar != 4 or len(grid) < 4:
        return False
    on, off = [], []
    for t0, times in grid:
        for beat in range(4):
            f = min(len(onset_env) - 1, int(times[beat * 4] * SAMPLE_RATE / HOP))
            v = float(onset_env[max(0, f - 1):f + 2].max())
            (on if beat in (1, 3) else off).append(v)
    return float(np.mean(on)) > 1.15 * float(np.mean(off))


# --------------------------------------------------------------------------- extras
def instrumental_line(notes: List[RawNote], mel: List[RawNote], grid, min_bars: int = 2) -> List[RawNote]:
    """Extra "intro riff": in stretches of at least `min_bars` bars without a sung melody (intro, solos),
    follow the top line of the instruments when it clearly stands out and moves (a hook, not a held chord)."""
    starts = [t0 for t0, _ in grid] + [grid[-1][0] + (grid[-1][1][1] - grid[-1][1][0]) * len(grid[-1][1])]
    has_mel = [any(a <= m.start < b for m in mel) for a, b in zip(starts, starts[1:])]
    runs, cur = [], []
    for b, h in enumerate(has_mel):
        if not h:
            cur.append(b)
        else:
            if len(cur) >= min_bars:
                runs.append(cur)
            cur = []
    if len(cur) >= min_bars:
        runs.append(cur)
    out: List[RawNote] = []
    for run in runs:
        a, z = starts[run[0]], starts[run[-1] + 1]
        cand = sorted((n for n in notes if a <= n.start < z and MEL_LO <= n.pitch <= MEL_HI),
                      key=lambda n: n.start)
        line: List[RawNote] = []
        i = 0
        while i < len(cand):
            group = [cand[i]]
            while i + 1 < len(cand) and cand[i + 1].start - group[0].start < 0.05:
                i += 1
                group.append(cand[i])
            i += 1
            group.sort(key=lambda n: n.pitch)
            top = group[-1]
            second = group[-2].amp if len(group) > 1 else 0.0
            if top.amp >= 0.35 and top.amp >= 1.2 * second:
                line.append(top)
        per_bar = len(line) / len(run)
        if per_bar >= 2 and len({n.pitch for n in line}) >= 3:
            out += [RawNote(start=n.start, end=n.end, pitch=n.pitch, amp=n.amp) for n in line]
    return out


def enrich_chords(chords, grid, acc_chroma: np.ndarray, slots: int) -> int:
    """Extra "richer chords": major chords become sus4 (resolving to major in the same bar), add9 or maj7
    only where the accompaniment clearly sounds that note. Returns how many labels were changed."""
    changed = 0
    for b, bar in enumerate(chords):
        times = grid[b][1]
        new = []
        for k, (s, lab) in enumerate(bar):
            e = bar[k + 1][0] if k + 1 < len(bar) else slots
            root, kind = None, None
            for r in sorted(ROOTS, key=len, reverse=True):
                if lab.startswith(r):
                    root, kind = ROOTS.index(r), lab[len(r):]
                    break
            if root is None or kind != "" or e - s < 8:
                new.append((s, lab))
                continue
            f0 = int(times[s] * SAMPLE_RATE / HOP)
            f1 = int((times[e - 1] + (times[1] - times[0])) * SAMPLE_RATE / HOP)
            fm = (f0 + f1) // 2
            seg = acc_chroma[:, f0:max(f0 + 1, f1)]
            if seg.shape[1] < 4:
                new.append((s, lab))
                continue
            v = seg.mean(axis=1)
            v1, v2 = acc_chroma[:, f0:fm].mean(axis=1), acc_chroma[:, fm:f1].mean(axis=1)
            third, fourth, ninth, seventh = (root + 4) % 12, (root + 5) % 12, (root + 2) % 12, (root + 11) % 12
            if v1[fourth] > 1.4 * v1[third] and v2[third] > 1.2 * v2[fourth]:
                mid = s + ((e - s) // 2) // 4 * 4
                new += [(s, lab + "sus4"), (mid, lab)]
                changed += 1
            elif v[seventh] > 0.55 * v[root] and v[seventh] > 1.5 * v[(root + 10) % 12]:
                new.append((s, lab + "maj7"))
                changed += 1
            elif v[ninth] > 0.55 * v[root] and v[ninth] > 0.8 * v[third]:
                new.append((s, lab + "add9"))
                changed += 1
            else:
                new.append((s, lab))
        chords[b] = new
    return changed


def bass_line(notes: List[RawNote], eighth_times: np.ndarray, semis: int, chord_per_8th, key,
              hi: int = 52) -> List[Optional[int]]:
    """Bass pitch class per 8th (already transposed by `semis`) from the low notes of the recording; None
    where the bass is unclear or does not fit (then the chord root is used)."""
    from .fingerstyle import _scale, _tones

    low = sorted((n for n in notes if n.pitch <= hi), key=lambda n: n.start)
    out: List[Optional[int]] = []
    for g, t in enumerate(eighth_times):
        t1 = eighth_times[g + 1] if g + 1 < len(eighth_times) else t + 0.25
        best, best_w = None, 0.0
        for n in low:
            if n.start > t1:
                break
            if n.end < t:
                continue
            overlap = min(n.end, t1) - max(n.start, t - 0.05)
            if overlap <= 0:
                continue
            w = n.amp * overlap * (1.5 if abs(n.start - t) < 0.06 else 1.0)
            if w > best_w:
                best, best_w = n, w
        if best is None or best.amp < 0.3:
            out.append(None)
            continue
        pc = (best.pitch + semis) % 12
        lab = chord_per_8th[g] if g < len(chord_per_8th) else None
        _, _, tones = _tones(lab or "")
        out.append(pc if (pc in tones or pc in _scale(key, lab)) else None)
    return out


def repeat_variation(mel_dict: Dict[int, Tuple[int, int]], chord_per_8th, E: int) -> List[int]:
    """Per bar: how many times the same music (chords + tune) was heard before (0, 1, 2+)."""
    seen: Dict[tuple, int] = {}
    out = []
    n_bars = (len(chord_per_8th) + E - 1) // E
    for b in range(n_bars):
        # same chords and (roughly) the same tune notes: a sung melody is never repeated exactly to the 8th
        sig = (tuple(chord_per_8th[b * E:(b + 1) * E]),
               tuple(sorted({mel_dict[g][0] for g in range(b * E, (b + 1) * E) if g in mel_dict})))
        if not sig[1]:
            out.append(0)
            continue
        out.append(min(2, seen.get(sig, 0)))
        seen[sig] = seen.get(sig, 0) + 1
    return out


def ending_bar(bars: List[Bar], key, inst: Instrument, style: str, level: int, slots: int) -> Optional[Bar]:
    """Extra "ending": one more bar with the home chord - held (easy), rolled (medium), or rolled and then
    harmonics at fret 12 when they fit the chord, else tremolo (advanced)."""
    from .render.common import chord_shape

    tonic, mode = key
    label = tonic + ("m" if mode == "minor" else "")
    prev = bars[-1]
    length = max(0.5, prev.end - prev.start)
    bar = Bar(index=prev.index + 1, start=prev.end, end=round(prev.end + length, 3), events=[],
              chords=[(0, label)])
    strings = [p for _, p in inst.strings]
    if style == "melody":
        root = ROOTS.index(tonic) if tonic in ROOTS else 0
        p = next(q for q in range(60, 80) if q % 12 == root)
        s = max(range(len(strings)), key=lambda k: (0 <= p - strings[k] <= 7, -abs(p - strings[k] - 2)))
        bar.events.append(Event(slot=0, notes=[Note(pitch=p, string=s, fret=p - strings[s], amp=0.7)]))
        return bar
    sh = chord_shape(label, inst)
    if not sh:
        return None
    chord = [Note(pitch=strings[s] + f, string=s, fret=f, amp=0.5) for s, f in enumerate(sh)]
    if level == 0:
        bar.events.append(Event(slot=0, notes=chord, strum="down"))
        return bar
    bar.events.append(Event(slot=0, notes=chord, roll=True))
    bar.text = "rolled chord"
    if level >= 2:
        half = slots // 2
        harm_pcs = {(p + 12) % 12 for p in strings}
        _, _, tones = _tones_of(label)
        color = (ROOTS.index(tonic) + (9 if mode == "major" else 10)) % 12    # C6 / Am7: still the home chord
        if harm_pcs <= tones | {color}:
            bar.events.append(Event(slot=half, notes=[Note(pitch=p + 12, string=s, fret=12, amp=0.5, harmonic=True)
                                                       for s, p in enumerate(strings)]))
            bar.text = "rolled chord, then harmonics"
        else:
            bar.events.append(Event(slot=half, notes=[Note(pitch=n.pitch, string=n.string, fret=n.fret, amp=0.5)
                                                       for n in chord], tremolo=True))
            bar.text = "rolled chord, then tremolo"
    return bar


def _tones_of(label: str):
    from .fingerstyle import _tones

    return _tones(label)


# --------------------------------------------------------------------------- main entry
def arrange(audio: np.ndarray, inst: Instrument, style: str = "fingerstyle", beats_per_bar: int = 0,
            tempo_hint: Optional[float] = None, sensitivity: float = 0.5,
            log: Callable[[str], None] = print, extras: Optional[ArrangeExtras] = None) -> Tuple[List[Bar], Dict]:
    import librosa

    x = extras or ArrangeExtras()

    if style not in STYLES:
        raise ValueError(f"Unknown style '{style}'. Choose from: {', '.join(STYLES)}")
    log("Detecting notes of all instruments ...")
    notes, act, fps = detect_notes(audio, WIDE, sensitivity)
    log(f"  {len(notes)} notes found")
    if len(notes) < 8:
        raise ValueError("Too few notes were found in this recording to arrange it.")
    log("Tracking the beat ...")
    onset_env = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=HOP)
    chroma = librosa.feature.chroma_cqt(y=audio, sr=SAMPLE_RATE, hop_length=HOP)
    found = {}
    swing = False
    for bpb in ((4, 3) if not beats_per_bar else (beats_per_bar,)):
        e8, tq = beat_grid(audio, onset_env, notes, tempo_hint, chroma, bpb)
        if detect_swing(notes, tq):
            swing = True
            e8 = swing_grid(e8, onset_env, tq)
        db, strength = find_downbeats(e8, chroma, onset_env, notes, bpb * 2, with_strength=True)
        found[bpb] = (strength, e8, tq, db)
    if not beats_per_bar:
        beats_per_bar = 3 if found[3][0] > found[4][0] + 0.3 else 4
        log(f"  time signature {beats_per_bar}/4 (detected)")
    _, eighths, tempo, downbeats = found[beats_per_bar]
    log(f"  tempo about {tempo:.0f} BPM (quarter note)")
    E = beats_per_bar * 2
    slots = E * 2
    duration = len(audio) / SAMPLE_RATE
    grid = build_bars(eighths, downbeats, E, duration)
    first = min(x.start for x in notes)
    while len(grid) > 1 and grid[1][0] <= first + 7.5 / tempo:
        grid.pop(0)

    log("Finding the melody ...")
    mel = extract_melody(act, fps, split_joined=x.split_repeats)
    log(f"  {len(mel)} melody notes")
    if x.intro_riff:
        riff = instrumental_line(notes, mel, grid)
        if riff:
            log(f"  intro/instrumental riff: {len(riff)} notes")
            mel = sorted(mel + riff, key=lambda n: n.start)
    accomp = [x for x in notes if not any(m.pitch == x.pitch and m.start - 0.1 < x.start < m.end for m in mel)]
    q_acc = quantize(accomp, grid)
    # chords from the accompaniment only: the tune's passing notes would otherwise change chord names
    acc_chroma = accompaniment_chroma(act, fps, mel, chroma.shape[1])
    key = detect_key(chroma, notes)
    chords = label_chords(grid, acc_chroma, q_acc, slots, key)
    key2 = refine_key(acc_chroma, chords)
    if key2 != key:
        key = key2
        chords = label_chords(grid, acc_chroma, q_acc, slots, key)
    if x.rich_chords:
        n_rich = enrich_chords(chords, grid, acc_chroma, slots)
        if n_rich:
            log(f"  {n_rich} richer chord(s) (sus4 / add9 / maj7)")

    # one chord label per slot for lookup
    flat_labels = [lab for bar in chords for _, lab in bar]
    # the song's key is always kept (only the tune's octave is chosen to fit the fretboard)
    semis, octv = choose_transposition([x.pitch for x in mel], flat_labels, inst, style, shifts=(0,))
    new_key = (ROOTS[(ROOTS.index(key[0]) + semis) % 12], key[1])
    if semis:
        from .analysis import spell
        log(f"  arranged in {spell(new_key[0], new_key)} {new_key[1]} (original key {spell(key[0], key)} {key[1]})")

    q_mel = quantize_eighths(mel, grid, slots)
    # target pitch for every melody position: whole phrases are moved by octaves so the tune sits where the
    # ukulele has room for it (and, in arrangements with accompaniment, room for chord notes under it);
    # then single stray notes are folded in and octave slips of the tracker are corrected
    order = sorted(q_mel)
    tops = {k: max(q_mel[k], key=lambda x: x.amp).pitch + semis + octv for k in order}
    comfy_hi = min(inst.highest, max(p for _, p in inst.strings) + (8 if style == "fingerstyle" else 10))
    lo_t = inst.lowest + 4 if style in ("fingerstyle", "chordmelody") else inst.lowest
    easy_pos = style == "fingerstyle" and x.level == 0 and x.easy_position
    fit_hi, fit_lo = comfy_hi, lo_t
    if easy_pos:
        # easy: whole phrases are placed in first position (up to fret 5 on the top string, down to the lowest
        # string) where they fit completely; single notes are never moved on their own, so the tune keeps its shape
        fit_hi, fit_lo = min(comfy_hi, max(p for _, p in inst.strings) + 5), inst.lowest
    phrases: List[List[Tuple[int, int]]] = []
    for k in order:
        g = k[0] * E + k[1] // 2
        if phrases and g - (phrases[-1][-1][0] * E + phrases[-1][-1][1] // 2) <= 4:
            phrases[-1].append(k)
        else:
            phrases.append([k])
    target = (fit_lo + fit_hi) / 2
    for ph in phrases:
        ps = np.array([tops[k] for k in ph])
        best = min(((-np.mean((ps + sh >= inst.lowest) & (ps + sh <= comfy_hi)) if easy_pos else 0.0),  # no folding
                    -np.mean((ps + sh >= fit_lo) & (ps + sh <= fit_hi)), abs(np.median(ps + sh) - target), sh)
                   for sh in (-24, -12, 0, 12, 24))
        for k in ph:
            tops[k] += best[-1]
    for k in order:
        while tops[k] < inst.lowest:
            tops[k] += 12
        while tops[k] > comfy_hi:
            tops[k] -= 12
    seq = [tops[k] for k in order]
    for i, k in enumerate(order):
        near = seq[max(0, i - 4):i] + seq[i + 1:i + 5]
        if not near:
            continue
        med = float(np.median(near))
        p = tops[k]
        for cand in (p - 12, p + 12):
            if abs(cand - med) < abs(p - med) - 6 and inst.lowest <= cand <= comfy_hi:
                p = cand
        tops[k] = p
    bars: List[Bar] = []
    pattern = strum_pattern(onset_env, grid, slots)
    picked: Dict[int, Event] = {}
    bar_text: Dict[int, str] = {}
    if style == "chords" and swing and x.swing_feel:
        pattern = list(range(0, slots, 2))           # swung songs: down on the beat, up on every off-beat
    if style == "fingerstyle":
        from .fingerstyle import arrange_fingerstyle, choose_pattern

        eighth_times = np.array([t for _, times in grid for t in times[::2]])
        mel_dict: Dict[int, Tuple[int, int]] = {}
        onsets = sorted(b * E + s // 2 for b, s in order)
        for i, (b, s) in enumerate(order):
            g = b * E + s // 2
            top = max(q_mel[(b, s)], key=lambda x: x.amp)
            g_end = int(np.argmin(np.abs(eighth_times - top.end)))
            nxt = onsets[i + 1] if i + 1 < len(onsets) else len(eighth_times)
            mel_dict[g] = (tops[(b, s)], max(g + 1, min(g_end, nxt)))
        chord_per_8th: List[Optional[str]] = []
        for b in range(len(grid)):
            labs_b = [(s, transpose_label(lab, semis)) for s, lab in chords[b]]
            for e in range(E):
                cur = labs_b[0][1] if labs_b else None
                for s, lab in labs_b:
                    if s <= 2 * e:
                        cur = lab
                chord_per_8th.append(cur)
        textures = choose_textures(audio, grid, tempo, first_melody_bar=min((b for b, _ in order), default=0))
        backbeat = has_backbeat(onset_env, grid, beats_per_bar)
        counts = {t: textures.count(t) for t in ("sparse", "pick", "strum")}
        log(f"  fingerstyle ({x.difficulty}): {choose_pattern(beats_per_bar, tempo, swing and x.swing_feel)} "
            f"picking; bars held/picked/strummed {counts['sparse']}/{counts['pick']}/{counts['strum']}"
            + ("; backbeat chucks" if backbeat else ""))
        low_g = inst.strings[0][1] < inst.strings[1][1]
        bass_at = None
        if x.bass_line and low_g:
            bass_at = bass_line(notes, eighth_times, semis, chord_per_8th, new_key)
            known = sum(b_ is not None for b_ in bass_at)
            log(f"  bass line on the low G string ({100 * known // max(1, len(bass_at))}% from the recording)")
        fstats: Dict[str, int] = {}
        variation = repeat_variation(mel_dict, chord_per_8th, E) if x.vary_repeats else None
        if variation:
            log(f"  repeated parts played differently: {sum(v == 1 for v in variation)} bar(s) with another "
                f"pattern, {sum(v >= 2 for v in variation)} bar(s) fuller")
        picked = arrange_fingerstyle(mel_dict, chord_per_8th, beats_per_bar, tempo, inst, textures, backbeat,
                                     extras=x, key=new_key, swing=swing, bass_at=bass_at, variation=variation,
                                     bar_text=bar_text, stats=fstats)
        if fstats:
            log("  fills: " + ", ".join(f"{v} {k}" for k, v in fstats.items()))
    for b, (t0, times) in enumerate(grid):
        t1 = grid[b + 1][0] if b + 1 < len(grid) else min(duration, t0 + (times[1] - times[0]) * slots)
        labs = [(s, transpose_label(lab, semis)) for s, lab in chords[b]]

        def chord_at(slot):
            cur = labs[0][1] if labs else None
            for s, lab in labs:
                if s <= slot:
                    cur = lab
            return cur

        events: List[Event] = []
        if style == "fingerstyle":
            for e in range(E):
                ev = picked.get(b * E + e)
                if ev is not None:
                    ev.slot = 2 * e
                    events.append(ev)
        elif style == "chords":
            for s in pattern:
                lab = chord_at(s)
                if lab:
                    ns = shape_notes(lab, inst)
                    if ns:
                        events.append(Event(slot=s, notes=ns, strum="down" if s % 4 == 0 else "up",
                                            accent=x.expression and x.level >= 1 and s == 0))
        else:
            for s in range(slots):
                group = q_mel.get((b, s), [])
                if not group:
                    continue
                p = tops[(b, s)]
                lab = chord_at(s)
                if style == "chordmelody" and lab and (s % (slots // 2) == 0 or any(ls == s for ls, _ in labs)):
                    events.append(Event(slot=s, notes=melody_voicing(p, lab, inst)))
                else:
                    events.append(Event(slot=s, notes=[Note(pitch=p, amp=0.7)]))
            # a chord on beat 1 even when the melody rests there
            if style == "chordmelody" and labs and not any(e.slot == 0 for e in events):
                ns = shape_notes(labs[0][1], inst)
                if ns:
                    events.insert(0, Event(slot=0, notes=ns))
        bars.append(Bar(index=b, start=round(float(t0), 3), end=round(float(t1), 3), events=events, chords=labs,
                        text=bar_text.get(b, "")))
    last = max(n_.end for n_ in notes)
    while len(bars) > 1 and (not bars[-1].events or bars[-1].start >= last - 0.1):
        bars.pop()
    if x.ending and bars:
        end_bar = ending_bar(bars, new_key, inst, style, x.level, slots)
        if end_bar is not None:
            bars.append(end_bar)
            log(f"  ending: {end_bar.text or 'final chord'}")
    log(f"  {len(bars)} bars")
    info = {"key": new_key, "original_key": key, "semis": semis, "octave": octv, "tempo": tempo,
            "beats_per_bar": beats_per_bar, "melody": mel, "grid": grid, "chroma": chroma, "onset_env": onset_env,
            "activations": act, "act_fps": fps, "chords_original": chords, "swing": swing}
    return bars, info
