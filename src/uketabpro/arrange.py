"""Arrange any music for ukulele.

Ukulele recordings are *transcribed* (see analysis.py). Other music - a band, a piano, a singer - has to be
*arranged*: this module finds the melody and the chords of the recording, moves them into a key and range
that suit the ukulele, and writes one of three versions:

* "chords"      - chord shapes with a strum pattern taken from the song's own rhythm,
* "melody"      - the tune as single notes,
* "chordmelody" - the tune on top of chord shapes on the main beats (fingerstyle arrangement).
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .analysis import (CHORD_TYPES, HOP, ROOTS, RawNote, beat_grid, build_bars, detect_key, detect_notes,
                       find_downbeats, label_chords, quantize, refine_key)
from .media import SAMPLE_RATE
from .model import STYLES, Bar, Event, Instrument, Note
WIDE = Instrument("Any instrument", [("low", 28)], max_fret=68)   # MIDI 28..96 for note detection
MEL_LO, MEL_HI = 55, 88      # where a lead melody (voice, lead instrument) usually lies


# --------------------------------------------------------------------------- melody
def extract_melody(act: Dict[str, np.ndarray], fps: float, lo: int = MEL_LO, hi: int = MEL_HI,
                   jump_cost: float = 0.12, on_thresh: float = 0.25, min_margin: float = 0.08) -> List[RawNote]:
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
    trans[:n_p, :n_p] = -jump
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
                if k - cuts[-1] >= min_len and note[max(f, k - 4):k + 1, s].min() < 0.6 * seg_level:
                    cuts.append(k)
        cuts.append(g + 1)
        for a, z in zip(cuts[:-1], cuts[1:]):
            if z - a >= min_len:
                notes.append(RawNote(a / fps, z / fps, int(pitches[s]), float(note[a:z, s].mean())))
                margins.append(_lead_margin(act["note"], a, z, int(pitches[s])))
        f = g + 1
    # judge lead presence over stretches of notes, not single notes (a sung note can be masked for a moment)
    keep = []
    for i, x in enumerate(notes):
        near = margins[max(0, i - 4):i + 5]
        if np.median(near) >= min_margin:
            keep.append(x)
    return keep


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


# --------------------------------------------------------------------------- key / range for ukulele
def _shape_cost(label: str, inst: Instrument) -> float:
    from .render.common import chord_shape

    shape = chord_shape(label, inst)
    if shape is None:
        return 6.0
    fretted = [f for f in shape if f > 0]
    return (max(fretted) - min(fretted) if fretted else 0) + 0.3 * sum(shape) + (1.5 if fretted and min(fretted) > 3 else 0)


def transpose_label(label: str, semis: int) -> str:
    for r in sorted(ROOTS, key=len, reverse=True):
        if label.startswith(r):
            return ROOTS[(ROOTS.index(r) + semis) % 12] + label[len(r):]
    return label


def choose_transposition(melody: List[int], chords: List[str], inst: Instrument, style: str) -> Tuple[int, int]:
    """Return (semitone shift of the key, extra octave shift of the melody) that suits the ukulele best."""
    lo, hi = inst.lowest, min(inst.highest, max(p for _, p in inst.strings) + 12)
    uniq = sorted(set(chords))
    best, best_cost = (0, 0), 1e9
    for semis in range(-6, 7):
        chord_cost = sum(_shape_cost(transpose_label(c, semis), inst) for c in uniq) / max(1, len(uniq))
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
                    range_cost = 20 * out + 0.05 * abs(np.median(ps) - (lo + hi) / 2)
            cost = chord_cost + range_cost + 0.15 * abs(semis)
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


# --------------------------------------------------------------------------- main entry
def arrange(audio: np.ndarray, inst: Instrument, style: str = "chordmelody", beats_per_bar: int = 0,
            tempo_hint: Optional[float] = None, sensitivity: float = 0.5,
            log: Callable[[str], None] = print) -> Tuple[List[Bar], Dict]:
    import librosa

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
    for bpb in ((4, 3) if not beats_per_bar else (beats_per_bar,)):
        e8, tq = beat_grid(audio, onset_env, notes, tempo_hint, chroma, bpb)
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
    mel = extract_melody(act, fps)
    log(f"  {len(mel)} melody notes")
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

    # one chord label per slot for lookup
    flat_labels = [lab for bar in chords for _, lab in bar]
    semis, octv = choose_transposition([x.pitch for x in mel], flat_labels, inst, style)
    new_key = (ROOTS[(ROOTS.index(key[0]) + semis) % 12], key[1])
    if semis:
        log(f"  arranged in {new_key[0]} {new_key[1]} (original key {key[0]} {key[1]})")

    q_mel = quantize(mel, grid)
    bars: List[Bar] = []
    pattern = strum_pattern(onset_env, grid, slots)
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
        if style == "chords":
            for s in pattern:
                lab = chord_at(s)
                if lab:
                    ns = shape_notes(lab, inst)
                    if ns:
                        events.append(Event(slot=s, notes=ns, strum="down" if s % 4 == 0 else "up"))
        else:
            for s in range(slots):
                group = q_mel.get((b, s), [])
                if not group:
                    continue
                top = max(group, key=lambda x: x.amp)
                p = top.pitch + semis + octv
                while p < inst.lowest:
                    p += 12
                while p > inst.highest:
                    p -= 12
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
        bars.append(Bar(index=b, start=round(float(t0), 3), end=round(float(t1), 3), events=events, chords=labs))
    last = max(x.end for x in notes)
    while len(bars) > 1 and (not bars[-1].events or bars[-1].start >= last - 0.1):
        bars.pop()
    log(f"  {len(bars)} bars")
    info = {"key": new_key, "original_key": key, "semis": semis, "octave": octv, "tempo": tempo,
            "beats_per_bar": beats_per_bar, "melody": mel, "grid": grid, "chroma": chroma, "onset_env": onset_env,
            "activations": act, "act_fps": fps, "chords_original": chords}
    return bars, info
