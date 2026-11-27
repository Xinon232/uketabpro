"""Song structure helpers: repeat detection and audio-vs-tab agreement checks."""

from __future__ import annotations

from typing import List, Set, Tuple

import numpy as np

from .analysis import HOP
from .media import SAMPLE_RATE
from .model import Bar, Repeat


def bar_signature(bar: Bar) -> Set[Tuple[int, int]]:
    return {(e.slot, p) for e in bar.events for p in e.pitches()}


def bar_similarity(a: Bar, b: Bar) -> float:
    sa, sb = bar_signature(a), bar_signature(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def find_repeats(bars: List[Bar], min_sim: float = 0.85, max_len: int = 8) -> List[Repeat]:
    """Find blocks of bars that are played several times in a row (nearly identically)."""
    repeats: List[Repeat] = []
    i = 0
    n = len(bars)
    while i < n:
        found = None
        for L in range(max_len, 0, -1):
            if i + 2 * L > n:
                continue
            times = 1
            while i + (times + 1) * L <= n and all(
                bar_similarity(bars[i + k], bars[i + times * L + k]) >= min_sim for k in range(L)
            ):
                times += 1
            # a single bar repeated twice is not worth a repeat sign
            if times >= 2 and L * times >= 3 and any(b.events for b in bars[i:i + L]):
                found = Repeat(start_bar=i, length=L, times=times)
                break
        if found:
            repeats.append(found)
            i += found.length * found.times
        else:
            i += 1
    return repeats


def bar_audio_match(bar: Bar, chroma: np.ndarray, slots: int = 16) -> float:
    """Cosine similarity between the audio chroma of the bar and the tab's pitch classes (duration-weighted)."""
    a = int(bar.start * SAMPLE_RATE / HOP)
    z = max(a + 1, int(bar.end * SAMPLE_RATE / HOP))
    audio = chroma[:, a:z].mean(axis=1) if z <= chroma.shape[1] else chroma[:, a:].mean(axis=1)
    tab = np.zeros(12)
    evs = sorted(bar.events, key=lambda e: e.slot)
    for k, e in enumerate(evs):
        dur = (evs[k + 1].slot if k + 1 < len(evs) else slots) - e.slot
        for p in e.pitches():
            tab[p % 12] += max(1, dur)
    na, nt = np.linalg.norm(audio), np.linalg.norm(tab)
    if na == 0 or nt == 0:
        return 0.0
    return float(audio @ tab / (na * nt))
