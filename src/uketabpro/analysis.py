"""Audio analysis: notes, beat grid, bars, quantization, cleanup, chords and key."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from collections import Counter

import numpy as np

from .media import SAMPLE_RATE
from .model import Bar, Event, Instrument, Note
from .vendor import basic_pitch

HOP = 512


@dataclass
class RawNote:
    start: float
    end: float
    pitch: int
    amp: float


@dataclass
class Analysis:
    notes: List[RawNote]
    activations: Dict[str, np.ndarray]   # basic-pitch note/onset activations (frames x 88)
    act_fps: float
    chroma: np.ndarray                   # 12 x frames (CQT chroma, HOP)
    onset_env: np.ndarray
    eighths: np.ndarray                  # times of the eighth-note grid
    tempo: float                         # quarter notes per minute
    downbeats: List[int]                 # indices into `eighths`


# --------------------------------------------------------------------------- notes
def detect_notes(audio: np.ndarray, inst: Instrument, sensitivity: float = 0.5) -> Tuple[List[RawNote], Dict, float]:
    """Polyphonic note detection with the Basic Pitch model.

    sensitivity 0..1: higher keeps quieter notes.
    """
    out = basic_pitch.run_inference(audio)
    lo_hz = 440.0 * 2 ** ((inst.lowest - 1 - 69) / 12)
    hi_hz = 440.0 * 2 ** ((inst.highest + 1 - 69) / 12)
    onset_t = float(np.interp(sensitivity, [0, 1], [0.7, 0.35]))
    frame_t = float(np.interp(sensitivity, [0, 1], [0.4, 0.22]))
    events = basic_pitch.output_to_notes(out, onset_thresh=onset_t, frame_thresh=frame_t, min_note_len_ms=80,
                                         min_freq=lo_hz, max_freq=hi_hz)
    notes = [RawNote(s, e, p, a) for s, e, p, a in events]
    fps = basic_pitch.frames_per_second()
    return notes, out, fps


# --------------------------------------------------------------------------- beats
def estimate_tempo(notes: List[RawNote], onset_env: np.ndarray, tempo_hint: Optional[float] = None,
                   chroma: Optional[np.ndarray] = None, beats_per_bar: int = 4) -> float:
    """Quarter-note tempo from the spacing of note onsets.

    Finds the smallest regular note spacing (the "tatum", usually the 8th or 16th note) in the onset
    intervals, then picks the quarter-note tempo that is 1, 2 or 4 tatums long and closest to a typical
    tempo (or to the user's hint). This avoids tempos that do not fit the notes at all.
    """
    import librosa

    starts = np.sort([x.start for x in notes])
    clusters = []
    for t in starts:
        if not clusters or t - clusters[-1] > 0.04:
            clusters.append(t)
    iois = np.diff(clusters)
    iois = iois[(iois > 0.06) & (iois < 1.5)]
    if len(iois) < 8:
        t = librosa.feature.tempo(onset_envelope=onset_env, sr=SAMPLE_RATE, hop_length=HOP)
        return float(np.atleast_1d(t)[0]) or 100.0
    taus = np.geomspace(0.07, 0.8, 400)
    scores = np.zeros(len(taus))
    for k, tau in enumerate(taus):
        r = iois / tau
        m = np.round(r)
        ok = (m >= 1) & (m <= 4) & (np.abs(r - m) < 0.08 * m)
        scores[k] = np.sum(1.0 / m[ok])
    # take the largest spacing that explains nearly as many intervals as the best one
    good = np.where(scores >= 0.9 * scores.max())[0]
    tau = float(taus[good[-1]])
    # refine with a least-squares fit over every interval that is a whole number of tatums
    r = iois / tau
    m = np.round(r)
    ok = (m >= 1) & (m <= 8) & (np.abs(r - m) < 0.12 * np.maximum(m, 1))
    if ok.sum() >= 4:
        tau = float(np.sum(iois[ok]) / np.sum(m[ok]))
    # k = tatums per quarter note; 3 and 6 mean triplets and 8 means 32nds, both less common than 1/2/4
    cands = [(60.0 / (tau * k), {3: 0.3, 6: 0.3, 8: 0.2}.get(k, 0.0)) for k in (1, 2, 3, 4, 6, 8)]
    cands = [(c, pen) for c, pen in cands if 45 <= c <= 200] or [(60.0 / tau, 0.0)]
    if tempo_hint:
        return min(cands, key=lambda cp: abs(np.log2(cp[0] / tempo_hint)))[0]
    # break ties between candidates with the onset-envelope tempo (which may be the 8th-note pulse)
    lib = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset_env, sr=SAMPLE_RATE, hop_length=HOP))[0])

    def cost(cp):
        c, pen = cp
        fit = min(abs(np.log2(c / lib)), abs(np.log2(c / (lib / 2)))) if lib > 0 else 0.0
        return fit + 0.25 * abs(np.log2(c / 95.0)) + pen

    return min(cands, key=cost)[0]


def beat_grid(audio: np.ndarray, onset_env: np.ndarray, notes: Optional[List[RawNote]] = None,
              tempo_hint: Optional[float] = None, chroma: Optional[np.ndarray] = None,
              beats_per_bar: int = 4) -> Tuple[np.ndarray, float]:
    """Return (eighth-note times, quarter-note tempo)."""
    import librosa

    quarter = estimate_tempo(notes or [], onset_env, tempo_hint, chroma, beats_per_bar)
    duration = len(audio) / SAMPLE_RATE
    # track the 8th-note pulse with the tempo fixed, so the tracker only has to find the phase
    _, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=SAMPLE_RATE, hop_length=HOP,
                                       bpm=2 * quarter, tightness=100, units="time")
    eighths = np.asarray(beats, dtype=float)
    step = 30.0 / quarter
    if len(eighths) < 4:
        eighths = np.arange(0, duration, step)
    # fill gaps where the tracker skipped pulses (long notes, rests)
    filled = [eighths[0]]
    for t in eighths[1:]:
        gap = t - filled[-1]
        n = int(round(gap / step))
        if n >= 2:
            filled += list(filled[-1] + np.arange(1, n) * gap / n)
        filled.append(t)
    eighths = np.array(filled)
    # extend the grid to cover the whole recording, plus one bar's worth before 0 for pickups
    head = np.arange(eighths[0] - step, -8 * step, -step)[::-1]
    tail = np.arange(eighths[-1] + step, duration + step, step)
    eighths = np.concatenate([head, eighths, tail])
    return eighths, quarter


def detect_swing(notes: List[RawNote], tempo: float, min_pairs: int = 10, min_ratio: float = 1.5) -> bool:
    """Swing: pairs of 8th notes played long-short (about 2:1) instead of evenly.

    Looks at consecutive gaps between note onsets that together fill one beat; this does not depend on where
    the beat tracker put the beats (in swung music it often lands on the off-beats). Measured: a swung
    recording (Addams Family) 40 swung pairs to 7 even ones; straight songs at most 0.16 swung per even pair.
    """
    P = 60.0 / tempo
    ons: List[float] = []
    for t in sorted(x.start for x in notes):
        if not ons or t - ons[-1] > 0.05:
            ons.append(t)
    if len(ons) < 4:
        return False
    ioi = np.diff(ons)
    even = swung = 0
    for a, b in zip(ioi, ioi[1:]):
        if abs(a + b - P) < 0.12 * P:
            dev = abs(a / (a + b) - 0.5)
            even += dev < 0.06
            swung += 0.11 < dev < 0.24
    return swung >= min_pairs and swung >= min_ratio * max(1, even)


def swing_grid(eighths: np.ndarray, onset_env: np.ndarray, tempo: float, ratio: float = 2 / 3) -> np.ndarray:
    """Rebuild the 8th grid for swung music: beats where the attacks are, off-beats at `ratio` of the beat.

    The even 8th grid of the beat tracker cannot follow swung music, so the beats are tracked again on an
    onset curve that rewards a beat followed by an attack two thirds of a beat later.
    """
    import librosa

    P = 60.0 / tempo
    lag = int(round(ratio * P * SAMPLE_RATE / HOP))
    env = onset_env / (np.percentile(onset_env, 99) + 1e-9)
    shifted = np.concatenate([env[lag:], np.zeros(lag)])
    swing_env = env + 0.7 * shifted
    _, beats = librosa.beat.beat_track(onset_envelope=swing_env, sr=SAMPLE_RATE, hop_length=HOP, bpm=tempo,
                                       tightness=100, trim=False, units="time")
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 4:
        return eighths
    # fill gaps where the tracker skipped beats
    full = [beats[0]]
    for b in beats[1:]:
        while b - full[-1] > 1.5 * P:
            full.append(full[-1] + P)
        full.append(b)
    while full[0] - P >= 0:
        full.insert(0, full[0] - P)
    beats = np.array(full)
    gaps = np.diff(beats)
    off = beats[:-1] + ratio * gaps
    out = np.empty(len(beats) + len(off))
    out[0::2] = beats
    out[1::2] = off
    return out


def _segment_mean(mat: np.ndarray, t0: float, t1: float) -> np.ndarray:
    a = int(t0 * SAMPLE_RATE / HOP)
    b = max(a + 1, int(t1 * SAMPLE_RATE / HOP))
    seg = mat[:, max(0, a):min(mat.shape[1], b)]
    if seg.shape[1] == 0:
        return np.zeros(mat.shape[0])
    return seg.mean(axis=1)


def find_downbeats(eighths: np.ndarray, chroma: np.ndarray, onset_env: np.ndarray, notes: List[RawNote],
                   eighths_per_bar: int, flex_penalty: float = 3.0, with_strength: bool = False):
    """Choose bar starts on the eighth grid with dynamic programming.

    A bar normally spans `eighths_per_bar` eighths. Bars one eighth longer/shorter are allowed with a
    penalty; that absorbs beat-tracking slips that would otherwise shift every following bar line.
    """
    n = len(eighths)
    E = eighths_per_bar
    step = float(np.median(np.diff(eighths)))
    # chord-change novelty: harmony of the bar before vs. the bar after each eighth
    nov = np.zeros(n)
    for i in range(n):
        left = _segment_mean(chroma, eighths[i] - E * step, eighths[i])
        right = _segment_mean(chroma, eighths[i], eighths[i] + E * step)
        nl, nr = np.linalg.norm(left), np.linalg.norm(right)
        if nl > 0 and nr > 0:
            nov[i] = 1 - float(left @ right) / (nl * nr)
    # onset strength
    frames = np.clip((eighths * SAMPLE_RATE / HOP).astype(int), 0, len(onset_env) - 1)
    ons = onset_env[frames]
    # loudness of notes starting near each eighth, and bass notes (lowest note sounding at that moment)
    counts = np.zeros(n)
    bass = np.zeros(n)
    starts = np.array([x.start for x in notes]) if notes else np.zeros(0)
    for x in notes:
        i = int(np.argmin(np.abs(eighths - x.start)))
        if abs(eighths[i] - x.start) < step / 2:
            counts[i] += x.amp
            near = [y.pitch for y in notes if abs(y.start - x.start) < E * step / 2]
            if x.pitch <= min(near):
                bass[i] += x.amp

    def norm(v):
        s = np.std(v)
        return (v - np.mean(v)) / s if s > 0 else v * 0

    score = 1.0 * norm(nov) + 0.6 * norm(ons) + 0.5 * norm(counts) + 1.0 * norm(bass)
    # the first note of a piece usually starts a bar (a pickup is the exception)
    if len(starts):
        i0 = int(np.argmin(np.abs(eighths - starts.min())))
        score[i0] += 2.0

    best = np.full(n, -np.inf)
    back = np.full(n, -1)
    for i in range(min(E, n)):
        best[i] = score[i]
    for i in range(n):
        for L, pen in ((E, 0.0), (E - 1, flex_penalty), (E + 1, flex_penalty)):
            j = i - L
            if j >= 0 and best[j] > -np.inf:
                v = best[j] + score[i] - pen
                if v > best[i]:
                    best[i] = v
                    back[i] = j
    end_candidates = range(max(0, n - E - 1), n)
    i = max(end_candidates, key=lambda k: best[k])
    path = []
    while i >= 0:
        path.append(int(i))
        i = int(back[i])
    path = path[::-1]
    # notes before the first bar line form a pickup bar: add bars in front until they are covered
    if len(starts):
        while path[0] - E >= 0 and eighths[path[0]] > starts.min() + step / 2:
            path.insert(0, path[0] - E)
    if with_strength:
        # how much the chosen bar lines stand out from the other eighths (used to pick the meter)
        inner = [k for k in path if starts.size and eighths[k] >= starts.min() - step and eighths[k] <= starts.max()]
        return path, float(np.mean(score[inner])) if inner else 0.0
    return path


# --------------------------------------------------------------------------- bars
def build_bars(eighths: np.ndarray, downbeats: List[int], eighths_per_bar: int, duration: float) -> List[Tuple[float, np.ndarray]]:
    """Return a list of (bar start, slot times) with 2*eighths_per_bar 16th slots per bar."""
    slots = eighths_per_bar * 2
    bars = []
    step = float(np.median(np.diff(eighths)))
    marks = list(downbeats)
    # last bar: extend by a regular bar length
    last_end = marks[-1] + eighths_per_bar
    for k, d in enumerate(marks):
        nxt = marks[k + 1] if k + 1 < len(marks) else last_end
        t0 = eighths[d]
        t1 = eighths[nxt] if nxt < len(eighths) else t0 + (nxt - d) * step
        # place slots by interpolating the eighth grid between t0 and t1 (absorbs slight tempo drift)
        idx = np.linspace(d, nxt, slots + 1)[:-1]
        grid_idx = np.arange(len(eighths))
        times = np.interp(idx, grid_idx, eighths, right=np.nan)
        if np.isnan(times).any():
            times = np.linspace(t0, t1, slots + 1)[:-1]
        # if the beat tracker squeezed or stretched the eighths here (e.g. in a fade-out), use the typical
        # eighth length instead; bars with one eighth more/less keep their own grid on purpose
        local = (t1 - t0) / max(1, nxt - d)
        if abs(local - step) > 0.1 * step:
            times = t0 + np.arange(slots) * (step * eighths_per_bar / slots)
        bars.append((float(t0), times))
        if t1 >= duration:
            break
    return bars



def detect_legato(audio: np.ndarray, notes: List[RawNote], act: Dict, fps: float, onset_env: np.ndarray,
                  inst: Instrument) -> Dict[int, int]:
    """Hammer-ons and pull-offs: notes sounded by the fretting hand, not picked.

    Returns {id(target note): source pitch}. A legato note follows the previous note closely (1-4 semitones,
    nothing played in between, the previous note still ringing) and starts with a much weaker attack: both
    the spectral flux and the high-frequency picking noise (> 2.5 kHz) are under 0.6x the median of similar
    note pairs. Pairs of two open-string pitches are string crossings, not legato. Measured: Addams Family
    cover 12 of 15 hammer-ons/pull-offs found, 2 false; Hey Jude (strummed and picked) 4 false in 1341 notes.
    """
    import librosa

    S = np.abs(librosa.stft(audio, n_fft=1024, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=1024)
    hf = np.log1p(S[freqs > 2500].sum(0))
    hf_flux = np.maximum(0, np.diff(hf, prepend=hf[:1]))
    opens = {p for _, p in inst.strings}
    ns = sorted(notes, key=lambda n: n.start)
    starts = np.array([x.start for x in ns])
    rows = []
    for i, x in enumerate(ns):
        prev = [p for p in ns[max(0, i - 12):i] if 0.08 < x.start - p.start < 0.4
                and 1 <= abs(p.pitch - x.pitch) <= 4]
        if not prev:
            continue
        p = prev[-1]
        # nothing else played between the two notes, nor together with the second one
        between = (starts > p.start + 0.04) & (starts < x.start - 0.04)
        together = np.abs(starts - x.start) < 0.05
        if between.any() or together.sum() > 1:
            continue
        if p.pitch in opens and x.pitch in opens:
            continue
        f = int(x.start * SAMPLE_RATE / HOP)
        e = float(onset_env[max(0, f - 1):f + 3].max(initial=0))
        h = float(hf_flux[max(0, f - 1):f + 3].max(initial=0))
        a = int(x.start * fps)
        ringing = float(act["note"][max(0, a - 3):a, p.pitch - 21].mean()) if a > 0 else 0.0
        rows.append((x, p.pitch, e, h, ringing))
    if len(rows) < 6:
        return {}
    env_med = float(np.median([r[2] for r in rows]))
    hf_med = float(np.median([r[3] for r in rows]))
    return {id(x): src for x, src, e, h, ringing in rows
            if e < 0.6 * env_med and h < 0.6 * hf_med and ringing > 0.3}


def apply_legato(bars: List[Bar], inst: Instrument) -> int:
    """After fretting: write the marked hammer-ons/pull-offs where both notes can be played on one string
    (moving the notes onto that string when needed). Returns how many were written."""
    order = [e for b in bars for e in sorted(b.events, key=lambda e: e.slot)]
    count = 0
    for a, b in zip(order, order[1:]):
        src = getattr(b, "_legato_src", None)
        if src is None:
            continue
        b.tech = None
        if len(b.notes) != 1 or not a.notes or a.perc:
            continue
        tgt = b.notes[0]
        srcs = [n for n in a.notes if n.pitch == src]
        if not srcs:
            continue
        sn = srcs[0]
        best = None
        for s, (_, op) in enumerate(inst.strings):
            f1, f2 = sn.pitch - op, tgt.pitch - op
            if not (0 <= f1 <= inst.max_fret and 0 <= f2 <= inst.max_fret) or abs(f2 - f1) > 4:
                continue
            if len(a.notes) > 1 and sn.string != s:
                continue                      # keep the chord as fingered; only its note's own string works
            if len(a.notes) > 1 and any(n.string == s for n in a.notes if n is not sn):
                continue
            cost = (s != tgt.string) + (s != sn.string) + 0.05 * max(f1, f2)
            if best is None or cost < best[0]:
                best = (cost, s, f1, f2)
        if best is None:
            continue
        _, s, f1, f2 = best
        sn.string, sn.fret, tgt.string, tgt.fret = s, f1, s, f2
        b.tech = "h" if tgt.pitch > sn.pitch else "p"
        count += 1
    for e in order:
        if hasattr(e, "_legato_src"):
            del e._legato_src
    return count


def quantize(notes: List[RawNote], bar_grid: List[Tuple[float, np.ndarray]]) -> Dict[Tuple[int, int], List[RawNote]]:
    """Assign each note onset to the nearest (bar, slot)."""
    all_times = []
    keys = []
    for b, (_, times) in enumerate(bar_grid):
        for s, t in enumerate(times):
            all_times.append(t)
            keys.append((b, s))
    all_times = np.array(all_times)
    out: Dict[Tuple[int, int], List[RawNote]] = {}
    for x in notes:
        k = int(np.argmin(np.abs(all_times - x.start)))
        out.setdefault(keys[k], []).append(x)
    return out


def cleanup(q: Dict[Tuple[int, int], List[RawNote]], all_notes: List[RawNote], inst: Instrument,
            min_amp: float = 0.3) -> Dict[Tuple[int, int], List[RawNote]]:
    """Remove octave overtones, duplicates, quiet ghosts and impossible notes."""
    n_strings = len(inst.strings)
    cleaned = {}
    starts = np.array([x.start for x in all_notes])
    order = np.argsort(starts)
    sorted_notes = [all_notes[i] for i in order]
    for key, group in q.items():
        group = [x for x in group if inst.lowest <= x.pitch <= inst.highest and x.amp >= min_amp]
        # duplicates: keep the loudest of each pitch
        by_pitch: Dict[int, RawNote] = {}
        for x in group:
            if x.pitch not in by_pitch or x.amp > by_pitch[x.pitch].amp:
                by_pitch[x.pitch] = x
        group = list(by_pitch.values())
        if not group:
            continue
        t = min(x.start for x in group)
        # notes that started shortly before and are still ringing
        ringing = {x.pitch: x for x in sorted_notes if t - 0.6 < x.start < t - 0.03 and x.end > t + 0.05}
        present = {x.pitch: x.amp for x in group}
        keep = []
        for x in group:
            lower = x.pitch - 12
            # An octave above a sounding note is its 2nd harmonic when it is clearly quieter than that note.
            # Real octaves (a C chord has both C4 and C5) are about equally loud and are kept.
            if lower in present and x.amp < 0.75 * present[lower]:
                continue
            if lower in ringing and len(group) == 1 and x.amp < 0.75 * ringing[lower].amp:
                continue
            keep.append(x)
        keep.sort(key=lambda x: -x.amp)
        keep = keep[:n_strings]
        if keep:
            cleaned[key] = keep
    return cleaned


# --------------------------------------------------------------------------- harmony
CHORD_TYPES = {
    "": [0, 4, 7],
    "m": [0, 3, 7],
    "7": [0, 4, 7, 10],
    "m7": [0, 3, 7, 10],
    "maj7": [0, 4, 7, 11],
    "sus4": [0, 5, 7],
    "add9": [0, 4, 7, 2],
}
# only written by the "richer chords" extra of arrangements; chord detection does not choose these by itself
RICH_ONLY = {"add9"}
ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


FLAT_KEYS = {("F", "major"), ("Bb", "major"), ("Eb", "major"), ("Ab", "major"), ("C#", "major"), ("F#", "major"),
             ("D", "minor"), ("G", "minor"), ("C", "minor"), ("F", "minor"), ("Bb", "minor"), ("Eb", "minor")}
SHARP_KEYS = {("G", "major"), ("D", "major"), ("A", "major"), ("E", "major"), ("B", "major"),
              ("E", "minor"), ("B", "minor"), ("F#", "minor"), ("C#", "minor")}
_TO_FLAT = {"C#": "Db", "F#": "Gb"}
_TO_SHARP = {"Ab": "G#", "Eb": "D#", "Bb": "A#"}


def spell(label: str, key: Tuple[str, str]) -> str:
    """Write a chord or key root the way musicians do in that key (Db in flat keys, G# in sharp keys)."""
    table = _TO_FLAT if key in FLAT_KEYS else _TO_SHARP if key in SHARP_KEYS else {}
    for r in sorted(table, key=len, reverse=True):
        if label.startswith(r):
            return table[r] + label[len(r):]
    return label


def _templates(key: Optional[Tuple[str, str]] = None):
    labels, mats, prior = [], [], []
    diatonic = set()
    if key:
        t = ROOTS.index(key[0])
        if key[1] == "minor":
            # natural minor + the major V (harmonic minor), common in songs
            degs = [(0, "m"), (2, "dim"), (3, ""), (5, "m"), (7, "m"), (7, ""), (8, ""), (10, "")]
        else:
            degs = [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"), (11, "dim")]
        diatonic = {(ROOTS[(t + d) % 12], q) for d, q in degs}
    for r in range(12):
        for name, ivs in CHORD_TYPES.items():
            if name in RICH_ONLY:
                continue
            v = np.zeros(12)
            for i in ivs:
                v[(r + i) % 12] = 1.0
            v[r] += 0.3  # root emphasis
            labels.append(ROOTS[r] + name)
            mats.append(v / np.linalg.norm(v))
            base = name if name in ("", "m") else ("m" if name.startswith("m") and name != "maj7" else "")
            pr = 1.0 if name in ("", "m") else (SUS_PRIOR if name == "sus4" else 0.9)  # plain triads are most common
            if key and name == "7" and r == (ROOTS.index(key[0]) + 7) % 12:
                pr = 1.0                                     # the key's V7 (G7 in C) is as common as a triad
            if diatonic and (ROOTS[r], base) not in diatonic:
                pr *= 0.88                                   # chords outside the key are less likely
            prior.append(pr)
    return labels, np.array(mats), np.array(prior)


def label_chords(bar_grid, chroma: np.ndarray, q: Dict[Tuple[int, int], List[RawNote]], slots: int,
                 key: Optional[Tuple[str, str]] = None, change_margin: float = 0.04,
                 mid_bar_margin: float = 0.1) -> List[List[Tuple[int, str]]]:
    """Chord names per half bar from audio chroma, the detected notes and the key."""
    labels, T, prior = _templates(key)
    result = []
    prev = None
    for b, (t0, times) in enumerate(bar_grid):
        bar_labels = []
        bar_end = times[-1] + (times[-1] - times[-2]) if len(times) > 1 else t0 + 2
        # bars with an even number of beats can change chord halfway; 3/4 etc. get one chord per bar
        if (slots // 4) % 2 == 0:
            half = slots // 2
            mid_t = times[half] if half < len(times) else bar_end
            parts = ((0, times[0], mid_t), (half, mid_t, bar_end))
        else:
            half = slots
            parts = ((0, times[0], bar_end),)
        first_v = None
        for slot, a, z in parts:
            v = _segment_mean(chroma, a, z)
            nv = np.zeros(12)
            lowest = None
            for s in range(slot, slot + half):
                for x in q.get((b, s), []):
                    nv[x.pitch % 12] += x.amp
                    if lowest is None or x.pitch < lowest:
                        lowest = x.pitch
            if np.linalg.norm(v) < 1e-6 and nv.sum() == 0:
                continue
            v = v / (np.linalg.norm(v) + 1e-9)
            if nv.sum() > 0:
                v = v + 0.35 * nv / np.linalg.norm(nv)
            if lowest is not None:
                v[lowest % 12] += BASS_WEIGHT  # the bass note is often the root
            v = v / np.linalg.norm(v)
            if slot and first_v is not None:
                # notes from the first half (often the bass) are usually still ringing
                v = v + 0.5 * first_v
                v = v / np.linalg.norm(v)
            if not slot:
                first_v = v
            sims = (T @ v) * prior
            i = int(np.argmax(sims))
            if prev is not None:
                pi = labels.index(prev)
                margin = mid_bar_margin if slot else change_margin
                if sims[i] - sims[pi] < margin:
                    i = pi
            lab = labels[i]
            if slot == 0 or lab != prev:
                if not bar_labels or bar_labels[-1][1] != lab:
                    bar_labels.append((slot, lab))
            prev = lab
        result.append(bar_labels)
    return result


BASS_WEIGHT = 0.15  # extra weight for the lowest note (often the root)
SUS_PRIOR = 0.82  # sus4 chords are rarer than plain triads (tuned on test songs)


MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _key_correlations(v: np.ndarray) -> Dict[Tuple[str, str], float]:
    out = {}
    for r in range(12):
        for mode, prof in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            out[(ROOTS[r], mode)] = float(np.corrcoef(v, np.roll(prof, r))[0, 1])
    return out


def detect_key(chroma: np.ndarray, notes: List[RawNote]) -> Tuple[str, str]:
    """First key estimate (Krumhansl-Schmuckler on the audio chroma). Returns (tonic, 'major'|'minor')."""
    corr = _key_correlations(chroma.mean(axis=1))
    return max(corr, key=corr.get)


def _diatonic(key: Tuple[str, str]) -> set:
    t = ROOTS.index(key[0])
    if key[1] == "minor":
        degs = [(0, "m"), (3, ""), (5, "m"), (7, "m"), (7, ""), (8, ""), (10, "")]
    else:
        degs = [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m")]
    return {(ROOTS[(t + d) % 12], q) for d, q in degs}


def _chord_root_quality(label: str) -> Tuple[str, str]:
    for r in sorted(ROOTS, key=len, reverse=True):
        if label.startswith(r):
            kind = label[len(r):]
            return r, ("m" if kind in ("m", "m7") else "")
    return label, ""


def refine_key(chroma: np.ndarray, chords: List[List[Tuple[int, str]]]) -> Tuple[str, str]:
    """Key from the audio plus the chords: how many chords fit the key, and whether the piece starts and
    ends on the key's home chord."""
    corr = _key_correlations(chroma.mean(axis=1))
    seq = [_chord_root_quality(lab) for bar in chords for _, lab in bar]
    if not seq:
        return max(corr, key=corr.get)
    best, best_score = None, -1e9
    for key, c in corr.items():
        dia = _diatonic(key)
        fit = sum(1 for ch in seq if ch in dia) / len(seq)
        home = (key[0], "m" if key[1] == "minor" else "")
        score = c + 0.6 * fit + 0.15 * (seq[0] == home) + 0.25 * (seq[-1] == home)
        if score > best_score:
            best, best_score = key, score
    return best


# --------------------------------------------------------------------------- events
def make_events(q: Dict[Tuple[int, int], List[RawNote]], n_bars: int, slots: int) -> List[List[Event]]:
    bars: List[List[Event]] = [[] for _ in range(n_bars)]
    for (b, s), group in sorted(q.items()):
        if b >= n_bars:
            continue
        bars[b].append(Event(slot=s, notes=[Note(pitch=x.pitch, amp=round(float(x.amp), 3)) for x in group]))
    return bars


def _pluck_repeat_fraction(onset_act: np.ndarray, fps: float, times: np.ndarray) -> float:
    """How often the note plucked at one 16th is plucked again at the next (tremolo repeats a note,
    an arpeggio cycles through different strings)."""
    seq = []
    for t in times:
        a, z = max(0, int((t - 0.03) * fps)), min(len(onset_act), int((t + 0.05) * fps) + 1)
        if z <= a:
            seq.append(None)
            continue
        m = onset_act[a:z].max(axis=0)
        seq.append(int(np.argmax(m)) if m.max() > 0.3 else None)
    pairs = [(x, y) for x, y in zip(seq, seq[1:]) if x is not None and y is not None]
    return sum(1 for x, y in pairs if x == y) / len(pairs) if pairs else 0.0


def tremolo_bars(notes: List[RawNote], grid, min_rate: float = 6.0, max_med_dur: float = 0.24,
                 min_run: int = 4, onset_act: Optional[np.ndarray] = None, fps: float = 0.0) -> List[bool]:
    """Find bars played with tremolo: many short, rapidly repeated note onsets."""
    flags = []
    for b, (t0, times) in enumerate(grid):
        t1 = grid[b + 1][0] if b + 1 < len(grid) else times[-1] + (times[-1] - times[-2])
        sel = [x for x in notes if t0 <= x.start < t1]
        if len(sel) < 8 or t1 <= t0:
            flags.append(False)
            continue
        rate = len(sel) / (t1 - t0)
        sixteenth = float(times[1] - times[0]) if len(times) > 1 else 0.125
        per_slot = rate * sixteenth  # onsets per 16th note; tremolo re-attacks faster than the grid
        med = float(np.median([x.end - x.start for x in sel]))
        by = {}
        for x in sel:
            by.setdefault(x.pitch, []).append(x.start)
        fast = 0
        for ts in by.values():
            if len(ts) >= 4 and np.median(np.diff(sorted(ts))) <= 0.28:
                fast += 1
        flags.append(rate >= min_rate and per_slot >= 1.6 and med <= max_med_dur and fast >= 1)
    # Tremolo comes in passages. Short runs are usually busy strumming, and treating those as tremolo
    # would rewrite real notes, so only runs of at least `min_run` bars count.
    out = [False] * len(flags)
    i = 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j + 1 < len(flags) and flags[j + 1]:
                j += 1
            is_run = j - i + 1 >= min_run
            if is_run and onset_act is not None and fps:
                # a let-ring arpeggio looks busy too, but it never plucks the same note twice in a row
                rep = np.mean([_pluck_repeat_fraction(onset_act, fps, grid[k][1]) for k in range(i, j + 1)])
                is_run = rep >= 0.1
            if is_run:
                out[i:j + 1] = [True] * (j - i + 1)
            i = j + 1
        else:
            i += 1
    return out


def tremolo_events(b: int, grid, act: np.ndarray, act_fps: float, q, inst: Instrument, slots: int) -> List[Event]:
    """Rebuild a tremolo bar: held melody (top sounding note per 8th) plus bass notes on the beats."""
    t0, times = grid[b]
    t_end = grid[b + 1][0] if b + 1 < len(grid) else times[-1] + (times[-1] - times[-2])
    bounds = list(times[::2]) + [t_end]
    melody = []
    for e in range(len(bounds) - 1):
        a = int(bounds[e] * act_fps)
        z = max(a + 1, int(bounds[e + 1] * act_fps))
        m = act[a:z].mean(axis=0)
        cands = [p for p in range(inst.lowest, inst.highest + 1) if m[p - 21] > 0.3]
        if not cands:
            melody.append(melody[-1] if melody else None)
            continue
        top = max(cands)
        if top - 12 in cands and m[top - 12 - 21] > 1.3 * m[top - 21]:
            top -= 12
        melody.append(top)
    events: List[Event] = []

    def bass_at(slot_lo, slot_hi, exclude):
        found = []
        for s in range(slot_lo, slot_hi):
            for x in q.get((b, s), []):
                if x.pitch != exclude and x.pitch not in [y.pitch for y in found]:
                    found.append(x)
        found.sort(key=lambda x: x.pitch)
        return [x.pitch for x in found[:2] if x.pitch < (exclude or 999) - 4]

    first_bass = bass_at(0, 2, melody[0])
    half = len(melody) // 2
    prev_mel = None
    for e, mel in enumerate(melody):
        slot = e * 2
        bass = first_bass if e == 0 else []
        if e == half:
            mid = bass_at(slot - 1, slot + 2, mel)
            if mid and mid != first_bass:
                bass = mid
        if mel is None:
            continue
        if mel == prev_mel and not bass:
            continue
        pitches = sorted(set(bass + [mel]))
        events.append(Event(slot=slot, notes=[Note(pitch=p, amp=0.6) for p in pitches], tremolo=True))
        prev_mel = mel
    return events


def detect_rests(bars: List[List[Event]], q_notes: Dict[Tuple[int, int], List[RawNote]],
                 bar_grid, slots: int) -> None:
    """Mark where sound stops clearly before the next event (rests)."""
    times = [t for _, ts in bar_grid for t in ts]
    flat = [(b, e) for b, evs in enumerate(bars) for e in evs]
    for k, (b, e) in enumerate(flat):
        group = q_notes.get((b, e.slot), [])
        if not group or e.tremolo:
            continue
        end_t = max(x.end for x in group)
        nxt = flat[k + 1] if k + 1 < len(flat) else None
        g_here = b * slots + e.slot
        g_next = (nxt[0] * slots + nxt[1].slot) if nxt else min(len(times), g_here + slots)
        if g_next - g_here < 4:
            continue  # do not clutter short notes with rests
        stop = int(np.searchsorted(times, end_t))
        if stop < g_next - 1 and stop - g_here >= 1:
            # snap to an 8th
            stop = stop + (stop % 2)
            if stop < g_next and (stop // slots) == b:
                e.rest_after = stop % slots


def detect_strums_and_accents(bars: List[List[Event]], q_notes, onset_env: np.ndarray, bar_grid) -> None:
    """Mark strummed bars with the standard strum motion and accent the strongest hits.

    Strum direction cannot be measured reliably from the audio (the notes of a strum arrive within a few
    milliseconds), so strummed bars get the motion players actually use: down on beats and 8th "&"s,
    up on the 16ths in between (or down on beats, up on "&"s when the bar has no 16ths).
    """
    vals = []
    for b, evs in enumerate(bars):
        for e in evs:
            t = bar_grid[b][1][e.slot]
            f = min(len(onset_env) - 1, int(t * SAMPLE_RATE / HOP))
            vals.append((e, float(onset_env[max(0, f - 1):f + 2].max())))
    if not vals:
        return
    strong = np.percentile([v for _, v in vals], 90)
    for e, v in vals:
        e.accent = bool(len(e.notes) >= 3 and v >= strong)
    for evs in bars:
        chordal = [e for e in evs if len(e.notes) >= 2 and not e.tremolo]
        played = [e for e in evs if not e.perc]       # chucks keep their own down-strum mark
        if len(played) < 7 or len(chordal) < 0.7 * len(played):
            for e in played:
                e.strum = None
            continue
        sixteenths = any(e.slot % 2 for e in chordal)
        for e in chordal:
            if sixteenths:
                e.strum = "down" if e.slot % 2 == 0 else "up"
            else:
                e.strum = "down" if e.slot % 4 == 0 else "up"


# --------------------------------------------------------------------------- chucks and knocks
def detect_percussive(audio: np.ndarray, notes: List[RawNote], onset_act: np.ndarray, act_fps: float,
                      min_strength: float = 0.4) -> List[Tuple[float, str]]:
    """Find chucks (muted strums) and knocks (taps on the body): clear attacks without a new pitched note.

    A chuck is a short burst of noise with most of its energy high up; a knock is a dull thump with its
    energy low down. Returns (time, "chuck" | "knock").
    """
    import librosa

    hop = 256
    env = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=hop)
    times = librosa.onset.onset_detect(onset_envelope=env, sr=SAMPLE_RATE, hop_length=hop, units="time",
                                       backtrack=False)
    if len(times) == 0:
        return []
    strong = min_strength * float(np.percentile(env, 99.5))
    spec = np.abs(librosa.stft(audio, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)
    starts = np.array([n.start for n in notes if n.amp >= 0.3])
    out = []
    for t in times:
        f = int(t * SAMPLE_RATE / hop)
        if f >= len(env) or env[f] < strong:
            continue
        if len(starts) and np.min(np.abs(starts - t)) < 0.06:
            continue                                   # a pitched note starts here: a normal pluck/strum
        a = max(0, int((t - 0.03) * act_fps))
        z = int((t + 0.06) * act_fps) + 1
        if onset_act[a:z].size and float(onset_act[a:z].max()) > 0.5:
            continue                                   # the note model hears a clear new note
        seg = spec[:, f:f + 5].mean(axis=1)
        total = float(seg.sum()) or 1.0
        high = float(seg[freqs > 2000].sum()) / total
        low = float(seg[freqs < 300].sum()) / total
        if high >= 0.25:
            out.append((float(t), "chuck"))
        elif low >= 0.25 and high < 0.15:
            out.append((float(t), "knock"))
    return out


def add_percussive_events(bars: List[List[Event]], hits: List[Tuple[float, str]], grid) -> int:
    """Put chucks/knocks on the 16th grid where no notes start. Returns how many were added."""
    flat = [(b, s, t) for b, (_, times) in enumerate(grid) for s, t in enumerate(times)]
    all_t = np.array([t for _, _, t in flat])
    added = 0
    for t, kind in hits:
        k = int(np.argmin(np.abs(all_t - t)))
        b, slot, _ = flat[k]
        if b >= len(bars) or any(e.slot == slot for e in bars[b]):
            continue
        bars[b].append(Event(slot=slot, notes=[], perc=kind, strum="down" if kind == "chuck" else None))
        bars[b].sort(key=lambda e: e.slot)
        added += 1
    return added


# --------------------------------------------------------------------------- full analysis
def analyze(audio: np.ndarray, inst: Instrument, beats_per_bar: int = 0, tempo_hint: Optional[float] = None,
            sensitivity: float = 0.5, log: Callable[[str], None] = print, percussive: bool = True,
            legato: bool = True) -> Tuple[Analysis, List[Bar], Dict]:
    import librosa

    log("Detecting notes (Basic Pitch model) ...")
    notes, act, fps = detect_notes(audio, inst, sensitivity)
    log(f"  {len(notes)} notes found")
    if len(notes) < 4:
        raise ValueError("No playable notes were found in this recording (is it ukulele/guitar music, "
                         "and is the tuning setting right?). Try a higher note sensitivity.")
    log("Tracking the beat ...")
    onset_env = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=HOP)
    chroma = librosa.feature.chroma_cqt(y=audio, sr=SAMPLE_RATE, hop_length=HOP)
    # Time signature: keep the one whose bar lines line up best with bass notes, chord changes and the
    # first note (when the user did not set it).
    found = {}
    swing = False
    for bpb in ((4, 3) if not beats_per_bar else (beats_per_bar,)):
        e8, tq = beat_grid(audio, onset_env, notes, tempo_hint, chroma, bpb)
        if detect_swing(notes, tq):
            swing = True
            e8 = swing_grid(e8, onset_env, tq)
        db, strength = find_downbeats(e8, chroma, onset_env, notes, bpb * 2, with_strength=True)
        found[bpb] = (strength, e8, tq, db)
    if swing:
        log("  swing feel (8th notes played long-short)")
    if not beats_per_bar:
        beats_per_bar = 3 if found[3][0] > found[4][0] + 0.3 else 4
        log(f"  time signature {beats_per_bar}/4 (detected)")
    _, eighths, tempo, downbeats = found[beats_per_bar]
    log(f"  tempo about {tempo:.0f} BPM (quarter note)")
    E = beats_per_bar * 2
    duration = len(audio) / SAMPLE_RATE
    grid = build_bars(eighths, downbeats, E, duration)
    # drop leading empty bars (silence before the music starts)
    first_note = min((x.start for x in notes), default=0.0)
    half_slot = 7.5 / tempo  # half a 16th note, in seconds
    while len(grid) > 1 and grid[1][0] <= first_note + half_slot:
        grid.pop(0)

    q = quantize(notes, grid)
    q = cleanup(q, notes, inst, min_amp=float(np.interp(sensitivity, [0, 1], [0.4, 0.2])))
    slots = E * 2
    key = detect_key(chroma, notes)
    ev_bars = make_events(q, len(grid), slots)
    trem = tremolo_bars(notes, grid, onset_act=act["onset"], fps=fps)
    if any(trem):
        log(f"  tremolo in {sum(trem)} bar(s)")
    for b, is_trem in enumerate(trem):
        if is_trem:
            ev_bars[b] = tremolo_events(b, grid, act["note"], fps, q, inst, slots)
    chords = label_chords(grid, chroma, q, slots, key)
    key2 = refine_key(chroma, chords)
    if key2 != key:
        key = key2
        chords = label_chords(grid, chroma, q, slots, key)
    if percussive:
        hits = detect_percussive(audio, notes, act["onset"], fps)
        add_percussive_events(ev_bars, hits, grid)
        kinds = Counter(e.perc for evs in ev_bars for e in evs if e.perc)
        if kinds:
            log(f"  {kinds.get('chuck', 0)} chuck(s), {kinds.get('knock', 0)} knock(s)")
    detect_rests(ev_bars, q, grid, slots)
    if legato:
        marks = detect_legato(audio, notes, act, fps, onset_env, inst)
        for (b, sl), group in q.items():
            src = [marks[id(x)] for x in group if id(x) in marks]
            if src and b < len(ev_bars):
                for ev in ev_bars[b]:
                    if ev.slot == sl and len(ev.notes) == 1:
                        ev._legato_src = src[0]       # checked against the frets in apply_legato()

    bars = []
    for b, ((t0, times), evs) in enumerate(zip(grid, ev_bars)):
        t1 = grid[b + 1][0] if b + 1 < len(grid) else min(duration, t0 + (times[-1] - times[0]) * slots / (slots - 1))
        bars.append(Bar(index=b, start=round(t0, 3), end=round(float(t1), 3), events=evs, chords=chords[b]))
    # trim trailing empty bars
    while len(bars) > 1 and not bars[-1].events:
        bars.pop()
    log(f"  {len(bars)} bars")

    analysis = Analysis(notes=notes, activations=act, act_fps=fps, chroma=chroma, onset_env=onset_env,
                        eighths=eighths, tempo=tempo, downbeats=downbeats)
    return analysis, bars, {"grid": grid, "quantized": q, "key": key, "beats_per_bar": beats_per_bar,
                            "swing": swing}
