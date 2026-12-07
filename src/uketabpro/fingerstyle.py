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

from .model import Instrument, Note

Voicing = Tuple[Tuple[int, int, int], ...]     # (string index, fret, pitch), melody/top note last

# picking patterns per 8th note: B = thumb (lowest note), B2 = second-lowest, M = next finger note (cycles
# upwards through the shape), C = pinch the whole shape, - = nothing
PATTERNS = {
    "arpeggio": ["B", "M", "M", "M", "B2", "M", "M", "M"],
    "travis": ["B", "M", "B2", "M", "B", "M", "B2", "M"],
    "pinch": ["C", "-", "M", "-", "C", "-", "M", "-"],
    "waltz": ["B", "-", "C", "-", "C", "-"],
    "arpeggio3": ["B", "M", "M", "M", "M", "M"],
}


def choose_pattern(beats_per_bar: int, tempo: float) -> str:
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
def voicings(top: int, label: str, strings: Tuple[int, ...], max_fret: int = 12) -> List[Tuple[float, Voicing]]:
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
    return out[:12]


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


def arrange_fingerstyle(melody: Dict[int, Tuple[int, int]], chord_at: List[Optional[str]], beats_per_bar: int,
                        tempo: float, inst: Instrument) -> Dict[int, List[Note]]:
    """melody: 8th index -> (pitch, end 8th index); chord_at: chord label per 8th index.

    Returns 8th index -> notes to play there.
    """
    from .render.common import chord_shape

    strings = tuple(p for _, p in inst.strings)
    E = beats_per_bar * 2
    pat = PATTERNS[choose_pattern(beats_per_bar, tempo)]
    if len(pat) != E:
        pat = ["B" if e % 2 == 0 else "M" for e in range(E)]
    n = len(chord_at)
    out: Dict[int, List[Note]] = {}

    ring: Optional[Tuple[int, int, int]] = None      # sounding melody note: (string, pitch, end index)
    hand: Voicing = ()
    hand_label = None
    hand_is_shape = False
    pos: Optional[float] = None
    cycle = 0
    last = None

    def shape_voicing(label: str) -> Voicing:
        sh = chord_shape(label, inst) if label else None
        if not sh:
            return ()
        return tuple(sorted(((s, f, strings[s] + f) for s, f in enumerate(sh)), key=lambda x: x[2]))

    for g in range(n):
        e = g % E
        if e == 0:
            cycle = 0
        lab = chord_at[g]
        if ring and g >= ring[2]:
            ring = None
        onset = melody.get(g)
        if onset is not None:
            p, end = onset
            v = _pick(voicings(p, lab or "", strings), pos) if lab else None
            if v is None:
                v = _pick(voicings(p, "", strings), pos)
            if v is None:
                continue
            hand, hand_label, hand_is_shape = v, lab, False
            ring = (v[-1][0], p, end)
        elif lab != hand_label or (ring is None and not hand_is_shape):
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
        role = pat[e]

        # phrase-end fill: no melody for the rest of the bar -> run up the chord
        rest_of_bar = all(melody.get(h) is None for h in range(g, g - e + E)) and ring is None
        if rest_of_bar and e >= E // 2 and (g // E) % 2 == 1 and acc:
            k = (e - E // 2) % len(acc)
            notes = [acc[k]]
        elif onset is not None:
            notes = [hand[-1]]
            under = [x for x in acc if x[0] != hand[-1][0]]
            if e == 0:
                notes += under[:3]
            elif e % 2 == 0 and under:
                notes += under[:1]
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
        if notes:
            seen = set()
            res = []
            for s, f, pch in notes:
                if s in seen:
                    continue
                seen.add(s)
                is_mel = onset is not None and (s, f, pch) == hand[-1]
                res.append(Note(pitch=pch, string=s, fret=f, amp=0.7 if is_mel else 0.45))
            out[g] = res
            last = notes[-1] if len(notes) == 1 else None
        else:
            last = None
    return out


def _dedupe(notes: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
    """One note per pitch (two strings sounding the same note are one note to the ear)."""
    seen, out = set(), []
    for x in notes:
        if x[2] not in seen:
            seen.add(x[2])
            out.append(x)
    return out
