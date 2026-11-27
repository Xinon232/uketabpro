"""Audio analysis: notes, beat grid, bars, quantization, cleanup, chords and key."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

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
    fps = out["note"].shape[0] / (len(audio) / SAMPLE_RATE)
    return notes, out, fps


# --------------------------------------------------------------------------- beats
def beat_grid(audio: np.ndarray, onset_env: np.ndarray, tempo_hint: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """Return (eighth-note times, quarter-note tempo)."""
    import librosa

    kwargs = {}
    if tempo_hint:
        kwargs["start_bpm"] = tempo_hint * 2 if tempo_hint < 100 else tempo_hint
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=SAMPLE_RATE, hop_length=HOP,
                                           units="time", **kwargs)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, dtype=float)
    duration = len(audio) / SAMPLE_RATE
    if len(beats) < 4:
        period = 60.0 / (tempo or 100.0)
        beats = np.arange(0, duration, period)

    # Decide whether the tracked pulse is the eighth note or the quarter note.
    if tempo_hint:
        pulse_is_eighth = abs(tempo - 2 * tempo_hint) < abs(tempo - tempo_hint)
    else:
        pulse_is_eighth = tempo >= 135
    if pulse_is_eighth:
        eighths = beats
        quarter_tempo = tempo / 2
    else:
        mids = (beats[:-1] + beats[1:]) / 2
        eighths = np.sort(np.concatenate([beats, mids]))
        quarter_tempo = tempo

    # extend the grid to cover the whole recording
    step = float(np.median(np.diff(eighths)))
    head = np.arange(eighths[0] - step, -step, -step)[::-1]
    tail = np.arange(eighths[-1] + step, duration + step, step)
    eighths = np.concatenate([head[head > -step / 2], eighths, tail])
    return eighths, quarter_tempo


def _segment_mean(mat: np.ndarray, t0: float, t1: float) -> np.ndarray:
    a = int(t0 * SAMPLE_RATE / HOP)
    b = max(a + 1, int(t1 * SAMPLE_RATE / HOP))
    seg = mat[:, max(0, a):min(mat.shape[1], b)]
    if seg.shape[1] == 0:
        return np.zeros(mat.shape[0])
    return seg.mean(axis=1)


def find_downbeats(eighths: np.ndarray, chroma: np.ndarray, onset_env: np.ndarray, notes: List[RawNote],
                   eighths_per_bar: int, flex_penalty: float = 1.5) -> List[int]:
    """Choose bar starts on the eighth grid with dynamic programming.

    A bar normally spans `eighths_per_bar` eighths. Bars one eighth longer/shorter are allowed with a
    penalty; that absorbs beat-tracking slips that would otherwise shift every following bar line.
    """
    n = len(eighths)
    E = eighths_per_bar
    step = float(np.median(np.diff(eighths)))
    # chord-change novelty around each eighth
    nov = np.zeros(n)
    for i in range(n):
        left = _segment_mean(chroma, eighths[i] - 2 * step, eighths[i])
        right = _segment_mean(chroma, eighths[i], eighths[i] + 2 * step)
        nl, nr = np.linalg.norm(left), np.linalg.norm(right)
        if nl > 0 and nr > 0:
            nov[i] = 1 - float(left @ right) / (nl * nr)
    # onset strength
    frames = np.clip((eighths * SAMPLE_RATE / HOP).astype(int), 0, len(onset_env) - 1)
    ons = onset_env[frames]
    # number of notes (and bass notes) starting near each eighth
    counts = np.zeros(n)
    bass = np.zeros(n)
    low = np.percentile([x.pitch for x in notes], 25) if notes else 0
    for x in notes:
        i = int(np.argmin(np.abs(eighths - x.start)))
        if abs(eighths[i] - x.start) < step / 2:
            counts[i] += x.amp
            if x.pitch <= low:
                bass[i] += x.amp

    def norm(v):
        s = np.std(v)
        return (v - np.mean(v)) / s if s > 0 else v * 0

    score = 1.0 * norm(nov) + 0.6 * norm(ons) + 0.8 * norm(counts) + 0.6 * norm(bass)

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
    return path[::-1]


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
}
ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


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
            v = np.zeros(12)
            for i in ivs:
                v[(r + i) % 12] = 1.0
            v[r] += 0.3  # root emphasis
            labels.append(ROOTS[r] + name)
            mats.append(v / np.linalg.norm(v))
            base = name if name in ("", "m") else ("m" if name.startswith("m") and name != "maj7" else "")
            pr = 1.0 if name in ("", "m") else 0.9          # plain triads are most common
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
        half = slots // 2
        bar_end = times[-1] + (times[-1] - times[-2]) if len(times) > 1 else t0 + 2
        mid_t = times[half] if half < len(times) else bar_end
        for slot, a, z in ((0, times[0], mid_t), (half, mid_t, bar_end)):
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
                v[lowest % 12] += 0.15  # the bass note is often the root
            v = v / np.linalg.norm(v)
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


MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def detect_key(chroma: np.ndarray, notes: List[RawNote]) -> Tuple[str, str]:
    """Krumhansl-Schmuckler key estimate. Returns (tonic, 'major'|'minor')."""
    v = chroma.mean(axis=1)
    nv = np.zeros(12)
    for x in notes:
        nv[x.pitch % 12] += (x.end - x.start) * x.amp
    if nv.sum() > 0:
        v = v / v.sum() + nv / nv.sum()
    best = (-2.0, "C", "major")
    for r in range(12):
        for mode, prof in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            c = float(np.corrcoef(v, np.roll(prof, r))[0, 1])
            if c > best[0]:
                best = (c, ROOTS[r], mode)
    return best[1], best[2]


# --------------------------------------------------------------------------- events
def make_events(q: Dict[Tuple[int, int], List[RawNote]], n_bars: int, slots: int) -> List[List[Event]]:
    bars: List[List[Event]] = [[] for _ in range(n_bars)]
    for (b, s), group in sorted(q.items()):
        if b >= n_bars:
            continue
        bars[b].append(Event(slot=s, notes=[Note(pitch=x.pitch, amp=round(float(x.amp), 3)) for x in group]))
    return bars


def tremolo_bars(notes: List[RawNote], grid, min_rate: float = 10.0, max_med_dur: float = 0.22) -> List[bool]:
    """Find bars played with tremolo: many short, rapidly repeated note onsets."""
    flags = []
    for b, (t0, times) in enumerate(grid):
        t1 = grid[b + 1][0] if b + 1 < len(grid) else times[-1] + (times[-1] - times[-2])
        sel = [x for x in notes if t0 <= x.start < t1]
        if len(sel) < 8 or t1 <= t0:
            flags.append(False)
            continue
        rate = len(sel) / (t1 - t0)
        med = float(np.median([x.end - x.start for x in sel]))
        by = {}
        for x in sel:
            by.setdefault(x.pitch, []).append(x.start)
        fast = 0
        for ts in by.values():
            if len(ts) >= 4 and np.median(np.diff(sorted(ts))) <= 0.28:
                fast += 1
        flags.append(rate >= min_rate and med <= max_med_dur and fast >= 1)
    # a lone tremolo bar between normal bars is more likely a busy normal bar
    out = []
    for i, f in enumerate(flags):
        nb = (i > 0 and flags[i - 1]) or (i + 1 < len(flags) and flags[i + 1])
        out.append(f and nb)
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
        if len(evs) < 7 or len(chordal) < 0.7 * len(evs):
            for e in evs:
                e.strum = None
            continue
        sixteenths = any(e.slot % 2 for e in chordal)
        for e in chordal:
            if sixteenths:
                e.strum = "down" if e.slot % 2 == 0 else "up"
            else:
                e.strum = "down" if e.slot % 4 == 0 else "up"


# --------------------------------------------------------------------------- full analysis
def analyze(audio: np.ndarray, inst: Instrument, beats_per_bar: int = 4, tempo_hint: Optional[float] = None,
            sensitivity: float = 0.5, log: Callable[[str], None] = print) -> Tuple[Analysis, List[Bar], Dict]:
    import librosa

    log("Detecting notes (Basic Pitch model) ...")
    notes, act, fps = detect_notes(audio, inst, sensitivity)
    log(f"  {len(notes)} notes found")
    log("Tracking the beat ...")
    onset_env = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=HOP)
    chroma = librosa.feature.chroma_cqt(y=audio, sr=SAMPLE_RATE, hop_length=HOP)
    eighths, tempo = beat_grid(audio, onset_env, tempo_hint)
    log(f"  tempo about {tempo:.0f} BPM (quarter note)")
    E = beats_per_bar * 2
    downbeats = find_downbeats(eighths, chroma, onset_env, notes, E)
    duration = len(audio) / SAMPLE_RATE
    grid = build_bars(eighths, downbeats, E, duration)
    # drop leading empty bars (silence before the music starts)
    first_note = min((x.start for x in notes), default=0.0)
    while len(grid) > 1 and grid[1][0] <= first_note - 0.05:
        grid.pop(0)
    log(f"  {len(grid)} bars")

    q = quantize(notes, grid)
    q = cleanup(q, notes, inst, min_amp=float(np.interp(sensitivity, [0, 1], [0.4, 0.2])))
    slots = E * 2
    key = detect_key(chroma, notes)
    ev_bars = make_events(q, len(grid), slots)
    trem = tremolo_bars(notes, grid)
    if any(trem):
        log(f"  tremolo in {sum(trem)} bar(s)")
    for b, is_trem in enumerate(trem):
        if is_trem:
            ev_bars[b] = tremolo_events(b, grid, act["note"], fps, q, inst, slots)
    chords = label_chords(grid, chroma, q, slots, key)
    detect_rests(ev_bars, q, grid, slots)

    bars = []
    for b, ((t0, times), evs) in enumerate(zip(grid, ev_bars)):
        t1 = grid[b + 1][0] if b + 1 < len(grid) else min(duration, t0 + (times[-1] - times[0]) * slots / (slots - 1))
        bars.append(Bar(index=b, start=round(t0, 3), end=round(float(t1), 3), events=evs, chords=chords[b]))
    # trim trailing empty bars
    while len(bars) > 1 and not bars[-1].events:
        bars.pop()

    analysis = Analysis(notes=notes, activations=act, act_fps=fps, chroma=chroma, onset_env=onset_env,
                        eighths=eighths, tempo=tempo, downbeats=downbeats)
    return analysis, bars, {"grid": grid, "quantized": q, "key": key}
