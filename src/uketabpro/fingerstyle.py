"""Fingerstyle arrangement: melody on top, a picked accompaniment underneath.

What arrangers do on the ukulele, and what this module does:

* the tune is always the highest note, played on the string that keeps the hand near the chord shape;
* the thumb plays a bass note (the lowest note of the shape) under melody notes that fall on a beat;
* beat 1 of a bar gets the full chord under the melody;
* while a melody note is held, the other fingers keep picking chord notes below it (the uke cannot sustain),
  in a pattern that fits the song's tempo and time signature (arpeggio, alternating thumb, pinches, waltz);
* when the singer rests, the whole chord shape is picked, and at the end of a phrase a short run up the chord
  fills the gap;
* the intro and other passages without melody get the picking pattern too, so nothing is empty.

All notes come from one hand position at a time (a chord shape with the melody note on top, at most 3 frets
wide), so the result is playable.
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from .model import Event, Instrument, Note

Voicing = Tuple[Tuple[int, int, int], ...]     # (string index, fret, pitch), melody/top note last

# picking patterns per 8th note: B = thumb (lowest note), B2 = second-lowest, M = next finger note (cycles
# upwards through the shape), C = pinch the whole shape, - = nothing
PATTERNS = {
    "arpeggio": ["B", "M", "M", "M", "B2", "M", "M", "M"],
    "travis": ["B", "M", "B2", "M", "B", "M", "B2", "M"],
    "pinch": ["C", "-", "M", "-", "C", "-", "M", "-"],
    "waltz": ["B", "-", "C", "-", "C", "-"],
    "arpeggio3": ["B", "M", "M", "M", "M", "M"],
    # swung songs: something on every off-beat, so the long-short feel is heard
    "shuffle": ["C", "M", "B2", "M", "B", "M", "B2", "M"],
    "shuffle3": ["B", "M", "C", "M", "C", "M"],
}
# a different pattern for a repeated passage (extra "vary repeated parts")
ALTERNATE = {"arpeggio": "travis", "travis": "arpeggio", "pinch": "travis", "waltz": "arpeggio3",
             "arpeggio3": "waltz", "shuffle": "arpeggio", "shuffle3": "arpeggio3"}


def choose_pattern(beats_per_bar: int, tempo: float, swing: bool = False) -> str:
    if swing and beats_per_bar in (3, 4):
        return "shuffle3" if beats_per_bar == 3 else "shuffle"
    if beats_per_bar == 3:
        return "arpeggio3" if tempo < 100 else "waltz"
    if beats_per_bar != 4:
        return "travis"
    if tempo >= 130:
        return "pinch"            # fast songs: 8th-note picking would be a blur
    if tempo < 85:
        return "arpeggio"         # ballads: flowing arpeggios
    return "travis"


def _tones(label: str) -> Tuple[int, int, frozenset]:
    from .analysis import CHORD_TYPES, ROOTS

    for r in sorted(ROOTS, key=len, reverse=True):
        if label.startswith(r) and label[len(r):] in CHORD_TYPES:
            root = ROOTS.index(r)
            ivs = CHORD_TYPES[label[len(r):]]
            return root, (root + ivs[1]) % 12, frozenset((root + i) % 12 for i in ivs)
    return -1, -1, frozenset()


@lru_cache(maxsize=4096)
def voicings(top: int, label: str, strings: Tuple[int, ...], max_fret: int = 12, wide: bool = False) -> List[Tuple[float, Voicing]]:
    """Hand positions with `top` as highest note and chord tones under it, best first.

    Always contains at least the melody note alone (when it can be played at all).
    """
    root, third, tones = _tones(label)
    out: List[Tuple[float, Voicing]] = []
    for ms, open_p in enumerate(strings):
        mf = top - open_p
        if not 0 <= mf <= max_fret:
            continue
        options = []
        for s, op in enumerate(strings):
            if s == ms:
                options.append([mf])
                continue
            opts: List[Optional[int]] = [None]
            for f in range(0, max_fret + 1):
                p = op + f
                if p < top and p % 12 in tones and (f == 0 or abs(f - mf) <= 3 or mf == 0):
                    opts.append(f)
            options.append(opts)
        for frets in itertools.product(*options):
            notes = [(s, f, strings[s] + f) for s, f in enumerate(frets) if f is not None]
            fretted = [f for _, f, _ in notes if f > 0]
            span = (max(fretted) - min(fretted)) if fretted else 0
            if span > 3:
                continue
            pcs = {p % 12 for s, f, p in notes if s != ms}
            low = min(p for _, _, p in notes)
            under = len({p for s, f, p in notes if s != ms})              # different pitches under the tune
            cost = (1.0 * max(0, span - 2) + 0.08 * sum(fretted) + 0.3 * len(fretted)
                    - 1.3 * min(3, under)                                # fuller is better (up to 3 under)
                    - (0.6 if third in pcs else 0)                       # the 3rd says major/minor
                    + (0.0 if (low % 12 == root or len(notes) == 1) else 0.4)  # root in the bass
                    + (0.0 if (top % 12) in tones else 0.3)
                    + 0.15 * mf                                          # low positions are easier
                    + (1.5 if ms == 0 and mf > 3 else 0.0))               # tune on the re-entrant G string: rarely
            notes.sort(key=lambda n: (n[0] == ms, n[2]))                 # accompaniment low->high, melody last
            out.append((cost, tuple(notes)))
    out.sort(key=lambda x: x[0])
    if not wide:
        return out[:12]
    # for whole-phrase planning: also the best shapes in every hand position (by melody string), so a chord
    # can be played up the neck when the tune is up there
    keep = out[:12]
    seen = {}
    for c, v in out[12:]:
        pos = min((f for _, f, _ in v if f > 0), default=0)
        k = (v[-1][0], pos)
        if seen.get(k, 0) < 2:
            seen[k] = seen.get(k, 0) + 1
            keep.append((c, v))
    return keep


def _position(v: Voicing) -> Optional[float]:
    fr = [f for _, f, _ in v if f > 0]
    return sum(fr) / len(fr) if fr else None


def _pick(cands: List[Tuple[float, Voicing]], prev_pos: Optional[float], melody_string: Optional[int] = None
          ) -> Optional[Voicing]:
    best, best_c = None, 1e9
    for c, v in cands:
        if melody_string is not None and v[-1][0] != melody_string:
            continue
        pos = _position(v)
        move = abs(pos - prev_pos) if (pos is not None and prev_pos is not None) else 0.0
        if c + 0.6 * move < best_c:
            best, best_c = v, c + 0.6 * move
    return best


TEXTURES = ("sparse", "pick", "strum")


def _shift_cost(prev: Voicing, v: Voicing, dt: float) -> float:
    """How hard it is for the fretting hand to get from shape `prev` to shape `v` in `dt` seconds.
    Free inside one hand position (4 frets, one finger per fret); outside it the cost grows with the distance
    and with how little time there is (a jump over a half note or a rest is easy, in an 8th it is not)."""
    pf = [f for _, f, _ in prev if f > 0]
    nf = [f for _, f, _ in v if f > 0]
    if not pf or not nf:
        return 0.0                                   # open strings: the hand is free to move
    out = max(0, max(nf) - (min(pf) + 3)) + max(0, (max(pf) - 3) - min(nf))
    if out == 0:
        return 0.0
    speed = min(3.0, 0.6 / max(dt, 0.1))
    return (0.5 + 0.5 * out) * speed


def _limit_cost(v: Voicing, level: int) -> float:
    """Easy stays in first position (frets 0-4), medium mostly below fret 7, advanced anywhere."""
    top = max((f for _, f, _ in v), default=0)
    return (2.0 * max(0, top - 4), 1.0 * max(0, top - 7), 0.0)[level]


def plan_positions(melody: Dict[int, Tuple[int, int]], chord_at: List[Optional[str]], strings: Tuple[int, ...],
                   tempo: float, level: int = 1) -> Dict[int, Voicing]:
    """Hand shape for every tune note, chosen for the whole tune at once (Viterbi): shape difficulty + how
    hard every move is. Unlike choosing note by note, this sees that a phrase goes up to fret 8 again two
    notes later and keeps the hand up there instead of bouncing between fret 1 and fret 8."""
    eighth = 30.0 / tempo
    keys = sorted(melody)
    if not keys:
        return {}
    cands: List[List[Tuple[float, Voicing]]] = []
    for g in keys:
        p = melody[g][0]
        lab = chord_at[g] if g < len(chord_at) else None
        c = voicings(p, lab or "", strings, wide=True) if lab else []
        if not c:
            c = voicings(p, "", strings, wide=True)
        cands.append([(cost + _limit_cost(v, level), v) for cost, v in c] or [(0.0, ())])
    INF = 1e18
    score = [cv[0] for cv in cands[0]]
    back: List[List[int]] = [[-1] * len(cands[0])]
    for i in range(1, len(keys)):
        dt = (keys[i] - keys[i - 1]) * eighth
        row, brow = [], []
        for c, v in cands[i]:
            best, bj = INF, -1
            for j, (_, pv) in enumerate(cands[i - 1]):
                t = score[j] + _shift_cost(pv, v, dt) if v and pv else score[j]
                if v and pv and v[-1][0] == pv[-1][0]:
                    t -= 0.2                         # same string as the last tune note: legato is possible
                if t < best:
                    best, bj = t, j
            row.append(best + c)
            brow.append(bj)
        score = row
        back.append(brow)
    j = min(range(len(score)), key=lambda k: score[k])
    out: Dict[int, Voicing] = {}
    for i in range(len(keys) - 1, -1, -1):
        v = cands[i][j][1]
        if v:
            out[keys[i]] = v
        j = back[i][j]
    return out


def arrange_fingerstyle(melody: Dict[int, Tuple[int, int]], chord_at: List[Optional[str]], beats_per_bar: int,
                        tempo: float, inst: Instrument, textures: Optional[List[str]] = None,
                        backbeat: bool = False, techniques: bool = True, extras=None,
                        key: Optional[Tuple[str, str]] = None, swing: bool = False,
                        bass_at: Optional[List[Optional[int]]] = None, variation: Optional[List[int]] = None,
                        bar_text: Optional[Dict[int, str]] = None, stats: Optional[Dict[str, int]] = None
                        ) -> Dict[int, Event]:
    """melody: 8th index -> (pitch, end 8th index); chord_at: chord label per 8th index;
    textures: per bar "sparse" (held chords under the tune), "pick" (picking pattern) or "strum"
    (strummed chords with the tune on top; chucks on 2 and 4 when the song has a backbeat).

    extras (model.ArrangeExtras): difficulty and the optional extras (fills, campanella, bass line, ...);
    key: (tonic, mode) of the arrangement, for scale runs; swing: the song is swung;
    bass_at: bass pitch class per 8th from the recording (None = chord root), used with a low G string;
    variation: per bar, how often its music was heard before (for "vary repeated parts");
    bar_text: filled with playing directions per bar ("let ring").

    Returns 8th index -> event to play there (slot not set).
    """
    from .model import ArrangeExtras
    from .render.common import chord_shape

    x = extras or ArrangeExtras()
    level = x.level
    strings = tuple(p for _, p in inst.strings)
    E = beats_per_bar * 2
    base_name = choose_pattern(beats_per_bar, tempo, swing and x.swing_feel)
    n = len(chord_at)
    n_bars = (n + E - 1) // E
    textures = list(textures or []) + ["pick"] * max(0, n_bars - len(textures or []))
    variation = list(variation or []) + [0] * max(0, n_bars - len(variation or []))
    if x.vary_repeats:
        # repeated music: another picking pattern the 2nd time, one step fuller texture from the 3rd time
        up = {"sparse": "pick", "pick": "strum", "strum": "strum"}
        textures = [up[t] if v >= 2 else t for t, v in zip(textures, variation)]

    def pattern_of(bar: int) -> List[str]:
        name = ALTERNATE.get(base_name, base_name) if (x.vary_repeats and variation[bar] == 1) else base_name
        p_ = PATTERNS[name]
        return p_ if len(p_) == E else ["B" if e % 2 == 0 else "M" for e in range(E)]

    shuffle_strum = swing and x.swing_feel
    plan = plan_positions(melody, chord_at, strings, tempo, level) if x.hand_planning else {}
    out: Dict[int, Event] = {}
    mel_at: Dict[int, Tuple[int, int, int]] = {}     # 8th index -> melody (string, fret, pitch) as played

    ring: Optional[Tuple[int, int, int]] = None      # sounding melody note: (string, pitch, end index)
    hand: Voicing = ()
    hand_label = None
    hand_is_shape = False
    pos: Optional[float] = None
    cycle = 0
    last = None
    prev_mel_string: Optional[int] = None

    def shape_voicing(label: str) -> Voicing:
        sh = chord_shape(label, inst) if label else None
        if not sh:
            return ()
        return tuple(sorted(((s, f, strings[s] + f) for s, f in enumerate(sh)), key=lambda x: x[2]))

    for g in range(n):
        e = g % E
        tex = textures[g // E]
        if e == 0:
            cycle = 0
        lab = chord_at[g]
        changed = lab != hand_label
        if ring and g >= ring[2]:
            ring = None
        onset = melody.get(g)
        if onset is not None:
            p, end = onset
            cands = voicings(p, lab or "", strings) if lab else []
            # staying on the string of the previous melody note makes hammer-ons, pull-offs and slides possible
            if prev_mel_string is not None:
                cands = [(c - (0.4 if v[-1][0] == prev_mel_string else 0), v) for c, v in cands]
            v = plan.get(g)
            if v is None:
                v = _pick(cands, pos) if cands else None
            if v is None:
                v = _pick(voicings(p, "", strings), pos)
            if v is None:
                continue
            hand, hand_label, hand_is_shape = v, lab, False
            ring = (v[-1][0], p, end)
            prev_mel_string = v[-1][0]
            mel_at[g] = v[-1]
        elif changed or (ring is None and not hand_is_shape):
            # chord change (or the melody stopped): move the hand to the new chord
            if ring is not None:
                v = _pick(voicings(ring[1], lab or "", strings), pos, melody_string=ring[0])
                hand = v if v is not None else tuple(x for x in hand if x[0] != ring[0]) + ((ring[0], 0, ring[1]),)
                hand_is_shape = False
            else:
                hand = shape_voicing(lab)
                hand_is_shape = True
            hand_label = lab
        if not hand:
            continue
        p_new = _position(hand)
        pos = p_new if p_new is not None else pos

        if ring is not None:
            acc = [x for x in hand if x[0] != ring[0] and x[2] < ring[1]]
        else:
            acc = list(hand)
        acc = _dedupe(sorted(acc, key=lambda x: x[2]))
        notes: List[Tuple[int, int, int]] = []
        strum = perc = None
        role = pattern_of(g // E)[e]
        long_note = onset is not None and onset[1] - g >= 2
        under = [x for x in acc if onset is None or x[0] != hand[-1][0]]

        if tex == "strum":
            if backbeat and onset is None and E == 8 and e in (2, 6):
                perc, strum = "chuck", "down"                      # chuck on 2 and 4
            elif e % 2 == 0:
                notes = ([hand[-1]] if (onset is not None or ring is not None) else []) + under
                strum = "down"
            elif onset is not None:
                notes = [hand[-1]] + under[-1:]
                strum = "up"
            elif (e % 4 == 3 or shuffle_strum) and acc:     # swung songs: an up-strum on every off-beat
                notes = ([hand[-1]] if ring is not None else []) + under[-2:]
                strum = "up"
        elif tex == "sparse":
            if onset is not None:
                notes = [hand[-1]]
                if e == 0 or changed:
                    notes += under[:3]
                elif e == E // 2 and E == 8:
                    notes += under[:1]
                elif long_note and level >= 1:
                    notes += _double_stop(hand[-1], under)
            elif (e == 0 or changed) and acc:
                notes = acc[:3] if ring is not None else list(acc)
        else:
            # phrase-end fill: no melody for the rest of the bar -> run up the chord
            rest_of_bar = all(melody.get(h) is None for h in range(g, g - e + E)) and ring is None
            if x.fills and rest_of_bar and e >= E // 2 and (g // E) % 2 == 1 and acc:
                k = (e - E // 2) % len(acc)
                notes = [acc[k]]
            elif onset is not None:
                notes = [hand[-1]]
                if e == 0:
                    notes += under[:3]
                elif e % 2 == 0 and under:
                    notes += under[:1]
                elif long_note and level >= 1:
                    notes += _double_stop(hand[-1], under)          # 3rd or 6th under a held offbeat note
            elif acc:
                if role == "B":
                    notes = [acc[0]]
                elif role == "B2":
                    notes = [acc[1] if len(acc) > 1 else acc[0]]
                elif role == "C":
                    notes = acc[:3]
                elif role == "M":
                    ups = _dedupe(acc[1:])
                    if len(ups) >= 2:
                        bounce = ups + ups[-2:0:-1]                      # up and back down the shape
                        notes = [bounce[cycle % len(bounce)]]
                        cycle += 1
                    elif ups:
                        # only two notes under the tune: rock between them
                        notes = [ups[0] if (last is None or last[2] != ups[0][2]) else acc[0]]
        if notes or perc:
            seen = set()
            res = []
            for s_, f, pch in notes:
                if s_ in seen:
                    continue
                seen.add(s_)
                is_mel = onset is not None and (s_, f, pch) == hand[-1]
                res.append(Note(pitch=pch, string=s_, fret=f, amp=0.7 if is_mel else 0.45))
            out[g] = Event(slot=0, notes=res, strum=strum, perc=perc)
            last = notes[-1] if len(notes) == 1 else None
        else:
            last = None

    if techniques:
        _add_techniques(out, mel_at, melody, textures, E, tempo, per_bars=(4, 1, 1)[level],
                        per_bar=(1, 1, 2)[level])
        if level >= 1:
            _add_walkups(out, chord_at, textures, E, strings, inst)
    if x.fills:
        _add_fills(out, melody, mel_at, chord_at, textures, E, inst, key, level,
                   campanella=x.campanella and strings[0] > strings[1], bar_text=bar_text, stats=stats)
    if x.bass_line and strings[0] < strings[1]:
        _add_bass(out, chord_at, bass_at, textures, E, inst, level, x.low_bass)
    if x.expression:
        _add_expression(out, melody, mel_at, textures, E, tempo, level, base_name, bar_text)
    if x.free_hand:
        _free_hand(out, E, tempo)
    for ev in out.values():
        if len(ev.notes) == 1 and not ev.perc:       # a single note is picked, neither strummed nor rolled
            ev.strum, ev.roll = None, False
    return out


def _free_hand(out: Dict[int, Event], E: int, tempo: float) -> None:
    """Before and after a fast leap of the hand (5+ frets in an 8th note), leave out the fretted chord notes
    of the neighbouring chord (open strings and the tune stay): the hand is then free to move in time."""
    eighth = 30.0 / tempo
    keys = sorted(g for g, ev in out.items() if any(n.fret for n in ev.notes))
    for a, b in zip(keys, keys[1:]):
        if (b - a) * eighth >= 0.35:
            continue
        ea, eb = out[a], out[b]
        fa = [n.fret for n in ea.notes if n.fret and not n.harmonic]
        fb = [n.fret for n in eb.notes if n.fret and not n.harmonic]
        if not fa or not fb or abs(min(fa) - min(fb)) < 5:
            continue
        for ev in (ea, eb):
            if len(ev.notes) < 2:
                continue
            top = max(ev.notes, key=lambda n: (n.amp, n.pitch))
            keep = [n for n in ev.notes if n is top or n.fret == 0]
            if len(keep) < len(ev.notes):
                ev.notes = sorted(keep, key=lambda n: n.pitch)


def _double_stop(top: Tuple[int, int, int], under: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
    """The chord note a 3rd or 6th under the tune (the sweetest intervals), if the shape has one."""
    best = [x for x in under if 3 <= top[2] - x[2] <= 9 and top[2] - x[2] not in (5, 6, 7)]
    return sorted(best, key=lambda x: abs(top[2] - x[2] - 4))[:1]


def _add_techniques(out: Dict[int, Event], mel_at, melody, textures, E: int, tempo: float, per_bars: int = 1,
                    per_bar: int = 1) -> None:
    """Hammer-ons, pull-offs and slides between neighbouring tune notes on the same string
    (at most `per_bar` in a bar, and only in every `per_bars`-th bar)."""
    eighth = 30.0 / tempo
    keys = sorted(mel_at)
    used: Dict[int, int] = {}
    for g1, g2 in zip(keys, keys[1:]):
        b = g2 // E
        blk = b // per_bars
        if used.get(blk, 0) >= per_bar or textures[b] == "strum" or g2 not in out or g1 not in out:
            continue
        if any(h in out for h in range(g1 + 1, g2)):
            continue                                   # something is picked in between
        (s1, f1, p1), (s2, f2, p2) = mel_at[g1], mel_at[g2]
        if s1 != s2 or (g2 - g1) * eighth > 0.45:
            continue
        d = f2 - f1
        tech = None
        if 1 <= d <= 2:
            tech = "h"
        elif -3 <= d <= -1:
            tech = "p"
        elif 3 <= d <= 5 and (g2 % 2 == 0) and melody[g2][1] - g2 >= 2:
            tech = "sl"                               # slide up into a long note on the beat
        if tech is None:
            continue
        ev = out[g2]
        ev.notes = [x for x in ev.notes if x.string == s2]   # the target note sounds alone (not picked)
        ev.tech = tech
        used[blk] = used.get(blk, 0) + 1


def _add_walkups(out: Dict[int, Event], chord_at, textures, E: int, strings, inst: Instrument) -> None:
    """A two-note run into the bass of a new chord when the bar before ends without melody."""
    lowest = min(strings)
    for g in range(2 * E, len(chord_at), E):
        b = g // E
        if b % 2 or textures[b] == "strum" or textures[b - 1] == "strum" or chord_at[g] == chord_at[g - 1]:
            continue
        if g not in out or not out[g].notes:
            continue
        if any(x.amp > 0.6 for h in (g - 2, g - 1) if h in out for x in out[h].notes):
            continue                                   # the tune is moving there
        if any(out[h].tech for h in (g - 2, g - 1) if h in out):
            continue
        target = min(out[g].notes, key=lambda x: x.pitch)
        t = target.pitch
        steps = (t - 2, t - 1) if t - 2 >= lowest else (t + 2, t + 1)
        run = []
        for p in steps:
            opts = [(s, p - op) for s, op in enumerate(strings) if 0 <= p - op <= 5]
            if not opts:
                break
            s, f = min(opts, key=lambda x: (x[0] != target.string, x[1]))
            run.append(Note(pitch=p, string=s, fret=f, amp=0.45))
        if len(run) == 2:
            out[g - 2] = Event(slot=0, notes=[run[0]])
            out[g - 1] = Event(slot=0, notes=[run[1]])


def _dedupe(notes: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
    """One note per pitch (two strings sounding the same note are one note to the ear)."""
    seen, out = set(), []
    for x in notes:
        if x[2] not in seen:
            seen.add(x[2])
            out.append(x)
    return out


# --------------------------------------------------------------------------- extras
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)


def _scale(key: Optional[Tuple[str, str]], chord: Optional[str]) -> frozenset:
    from .analysis import ROOTS

    if key and key[0] in ROOTS:
        t = ROOTS.index(key[0])
        return frozenset((t + i) % 12 for i in (MINOR if key[1] == "minor" else MAJOR))
    root, _, tones = _tones(chord or "")
    if root < 0:
        return frozenset((i % 12) for i in MAJOR)
    return frozenset((root + i) % 12 for i in (MINOR if (root + 3) % 12 in tones else MAJOR))


def _step(p: int, n: int, d: int, pcs: frozenset) -> int:
    """n scale steps from p in direction d (+1 up, -1 down)."""
    for _ in range(n):
        p += d
        while p % 12 not in pcs:
            p += d
    return p


def _finger_line(pitches: List[int], strings: Tuple[int, ...], pos: Optional[float], campanella: bool,
                 span: int, max_fret: int = 12) -> Optional[List[Tuple[int, int]]]:
    """Strings and frets for a run of single notes. Campanella: every note on another string than the one
    before (so they ring into each other), all within a small hand position."""
    opts = [[(s, p - op) for s, op in enumerate(strings) if 0 <= p - op <= max_fret] for p in pitches]
    if any(not o for o in opts):
        return None
    INF = 1e9
    cost = [[(0.3 * abs(f - pos) if (pos is not None and f > 0) else 0.0) + 0.08 * f for s, f in opts[0]]]
    back: List[List[int]] = [[-1] * len(opts[0])]
    for i in range(1, len(opts)):
        row, brow = [], []
        for s, f in opts[i]:
            best, bj = INF, -1
            for j, (ps, pf) in enumerate(opts[i - 1]):
                c = cost[-1][j]
                if c >= INF:
                    continue
                both = f > 0 and pf > 0
                if campanella:
                    if s == ps:
                        c += 4.0
                    if both and abs(f - pf) > span:
                        continue
                    c += 0.15 * abs(f - pf) + 0.1 * f
                else:
                    c += (0.5 * abs(f - pf) if both else 0.2) + (0.3 if s != ps else 0.0) + 0.08 * f
                if c < best:
                    best, bj = c, j
            row.append(best)
            brow.append(bj)
        cost.append(row)
        back.append(brow)
    j = min(range(len(cost[-1])), key=lambda k: cost[-1][k])
    if cost[-1][j] >= INF:
        return None
    path = []
    for i in range(len(opts) - 1, -1, -1):
        path.append(opts[i][j])
        j = back[i][j]
    path.reverse()
    fretted = [f for _, f in path if f > 0]
    if fretted and max(fretted) - min(fretted) > span + 1:
        return None
    return path


def _hand_pos(out: Dict[int, Event], g: int) -> Optional[float]:
    for h in range(g, max(-1, g - 8), -1):
        ev = out.get(h)
        if ev and ev.notes:
            fr = [n.fret for n in ev.notes if n.fret]
            if fr:
                return sum(fr) / len(fr)
    return None


def _add_fills(out: Dict[int, Event], melody, mel_at, chord_at, textures, E: int, inst: Instrument,
               key, level: int, campanella: bool, bar_text: Optional[Dict[int, str]],
               stats: Optional[Dict[str, int]] = None) -> int:
    """When the tune rests: a scale run into the next tune note, an echo of the last few tune notes, or a
    rolled chord. The kind changes from fill to fill; how long and how often depends on the difficulty."""
    from .render.common import chord_shape

    strings = tuple(p for _, p in inst.strings)
    hi = max(strings) + 10
    keys = sorted(mel_at)
    min_gap = (6, 4, 3)[level]
    every = (4, 2, 1)[level]                          # at most one fill per this many bars
    length = (0, 3, 4)[level]
    kinds = ["roll"] if level == 0 else ["run", "echo", "roll"]
    k_i, last_bar, placed = 0, -99, 0
    for g1, g2 in zip(keys, keys[1:]):
        a = max(melody[g1][1], g1 + 1)
        gap = g2 - a
        b = (g2 - 1) // E
        if gap < min_gap or b - last_bar < every or (out.get(g2) and out[g2].tech):
            continue
        if textures[a // E] == "strum" or textures[b] == "strum":
            continue
        lab = chord_at[a]
        for t in range(len(kinds)):
            kind = kinds[(k_i + t) % len(kinds)]
            new: Dict[int, Event] = {}
            ring = False
            if kind == "roll":
                sh = chord_shape(lab, inst) if lab else None
                if not sh:
                    continue
                ns = [Note(pitch=strings[s] + f, string=s, fret=f, amp=0.45) for s, f in enumerate(sh)]
                new[a] = Event(slot=0, notes=ns, roll=True)
                for h in range(a + 1, g2):            # let the rolled chord ring until the tune comes back
                    new[h] = None
            else:
                L = min(gap, length)
                if kind == "run":
                    p2 = melody[g2][0]
                    pcs = _scale(key, lab)
                    seqs = [[_step(p2, k, +1, pcs) for k in range(L, 0, -1)],      # from above
                            [_step(p2, k, -1, pcs) for k in range(L, 0, -1)]]      # from below
                    if placed % 2:
                        seqs.reverse()
                    seq = next((s_ for s_ in seqs if min(s_) >= inst.lowest and max(s_) <= hi), None)
                else:                                  # echo of the last tune notes before the gap
                    motif = [k for k in keys if g1 - 2 * E < k <= g1][-L:]
                    if len(motif) < 3 or chord_at[motif[0]] != lab:
                        continue
                    seq = [melody[k][0] for k in motif]
                    if min(seq) - 12 >= inst.lowest + 2:
                        seq = [p - 12 for p in seq]
                if not seq:
                    continue
                pos = _hand_pos(out, a)
                path = None
                if campanella and level >= 1:
                    path = _finger_line(seq, strings, pos, True, span=(3, 3, 4)[level])
                    ring = path is not None and sum(p1[0] == p2_[0] for p1, p2_ in zip(path, path[1:])) == 0
                    if not ring:
                        path = None
                if path is None:
                    path = _finger_line(seq, strings, pos, False, span=4)
                if path is None:
                    continue
                start = g2 - len(seq)
                for i, (p, (s, f)) in enumerate(zip(seq, path)):
                    new[start + i] = Event(slot=0, notes=[Note(pitch=p, string=s, fret=f, amp=0.5)])
            for h, ev in new.items():
                if ev is None:
                    out.pop(h, None)
                else:
                    out[h] = ev
            if ring and bar_text is not None:
                bar_text.setdefault((g2 - 1) // E, "let ring")
            if stats is not None:
                stats[kind] = stats.get(kind, 0) + 1
                if ring:
                    stats["campanella"] = stats.get("campanella", 0) + 1
            k_i = (k_i + t + 1) % len(kinds)
            last_bar = b
            placed += 1
            break
    return placed


def _add_bass(out: Dict[int, Event], chord_at, bass_at, textures, E: int, inst: Instrument, level: int,
              low_only: bool = True) -> None:
    """Low G tuning: the thumb plays the bass of the recording (or the chord root when the bass is unclear)
    on the low G string: on beat 1 (easy), beats 1 and 3 (medium) or every beat (advanced)."""
    low = inst.strings[0][1]
    bpb = E // 2
    beats = {0} if level == 0 else ({0, bpb // 2} if (level == 1 and bpb == 4) else
                                     ({0} if level == 1 else set(range(bpb))))
    for g, lab in enumerate(chord_at):
        e = g % E
        if e % 2 or (e // 2) not in beats or not lab or textures[g // E] == "strum":
            continue
        root, _, _ = _tones(lab)
        pc = bass_at[g] if (bass_at and g < len(bass_at) and bass_at[g] is not None) else root
        if pc is None or pc < 0:
            continue
        ev = out.get(g)
        if ev is not None and (ev.tech or ev.perc or ev.roll):
            continue
        others = [n for n in (ev.notes if ev else []) if n.string != 0]
        if ev is not None and any(n.string == 0 and n.amp > 0.6 for n in ev.notes):
            continue                                   # the tune is on the G string here
        fr = [n.fret for n in others if n.fret]
        best = None
        for f in range(0, 5 if low_only else 8):
            if (low + f) % 12 != pc:
                continue
            if f and fr and max(fr + [f]) - min(fr + [f]) > 3:
                continue
            if others and low + f >= min(n.pitch for n in others):
                continue
            if best is None or f < best:
                best = f
        if best is None and not low_only:
            # the bass note is already the lowest note on another string (e.g. C on the open C string):
            # leave the low G string out so that note is the bass
            if ev is not None and others and min(others, key=lambda n: n.pitch).pitch % 12 == pc:
                ev.notes = others
            continue
        if best is None:
            # C, C# or D: not on the low G string below the C string - play it on the C string (frets 0-2) and
            # leave the low G string out, so it is the lowest note
            c_op = inst.strings[1][1]
            fc = next((f for f in range(0, 3) if (c_op + f) % 12 == pc), None)
            rest = [n for n in others if n.string != 1]
            if fc is None or any(n.pitch <= c_op + fc for n in rest) or \
                    (ev is not None and any(n.string == 1 and n.amp > 0.6 for n in ev.notes)):
                continue
            fr2 = [n.fret for n in rest if n.fret] + ([fc] if fc else [])
            if fr2 and max(fr2) - min(fr2) > 3:
                continue
            bass = Note(pitch=c_op + fc, string=1, fret=fc, amp=0.45)
            if ev is None:
                out[g] = Event(slot=0, notes=[bass])
            else:
                ev.notes = [bass] + rest
            continue
        bass = Note(pitch=low + best, string=0, fret=best, amp=0.45)
        if ev is None:
            out[g] = Event(slot=0, notes=[bass])
        else:
            ev.notes = [bass] + others


def _add_expression(out: Dict[int, Event], melody, mel_at, textures, E: int, tempo: float, level: int,
                    pattern: str, bar_text: Optional[Dict[int, str]]) -> None:
    """Sparing playing directions: "let ring" where picked sections start, an accent on the highest note of
    each phrase, and (advanced, slow songs) tremolo on long held tune notes."""
    if bar_text is not None:
        for b, t in enumerate(textures):
            if t in ("pick", "sparse") and (b == 0 or textures[b - 1] == "strum") and pattern != "pinch":
                if any(g // E == b for g in out):
                    bar_text.setdefault(b, "let ring")
    keys = sorted(mel_at)
    phrase: List[int] = []
    for k in keys + [None]:
        if k is not None and phrase and k - melody[phrase[-1]][1] <= 2:
            phrase.append(k)
            continue
        if len(phrase) >= 4:
            top = max(phrase, key=lambda h: (melody[h][0], -h))
            if top % 2 == 0 and top in out and out[top].notes and not out[top].tech:
                out[top].accent = True
        phrase = [k] if k is not None else []
    if level >= 2 and tempo < 90:
        for k in keys:
            if melody[k][1] - k >= 4 and textures[k // E] == "sparse" and k in out and not out[k].tech:
                out[k].tremolo = True
