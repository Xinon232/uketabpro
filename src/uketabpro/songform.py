"""Song form: which bars repeat, sections, repeat signs, note voting across repetitions, title clean-up.

Everything here works from the recording itself (no online services):

* Every bar is compared with every other bar, by sound (chroma per 8th note) and by detected notes.
* Runs of bars that match at the same distance ("bars 13-16 sound like bars 17-20") are repetitions.
  Bars at the same position in different repetitions form a *group*.
* Voting: in a group of 3 or more repetitions, a note found in only one of them is most likely a
  detection error and is removed; a note found in most of them but missing in one is added back when
  the audio shows some evidence for it there.
* Sections: boundaries where the music changes, segments that sound alike get the same letter.
* Repeat signs: consecutive repetitions that are (nearly) the same are written once.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .analysis import HOP
from .media import SAMPLE_RATE
from .model import Bar, Event, Note, Repeat, Score, Section


@dataclass
class Form:
    sim: np.ndarray                 # bar x bar similarity, 0..1
    groups: List[List[int]]         # bars at the same position in different repetitions
    runs: List[Tuple[int, int, int]]  # (start bar, other start bar, length) of matching passages


# --------------------------------------------------------------------------- similarity
def _bar_audio_vectors(score: Score, chroma: np.ndarray) -> np.ndarray:
    eighths = score.slots_per_bar // 2
    out = []
    for b in score.bars:
        edges = np.linspace(b.start, b.end, eighths + 1)
        cols = []
        for a, z in zip(edges[:-1], edges[1:]):
            fa = int(a * SAMPLE_RATE / HOP)
            fz = max(fa + 1, int(z * SAMPLE_RATE / HOP))
            seg = chroma[:, max(0, fa):min(chroma.shape[1], fz)]
            v = seg.mean(axis=1) if seg.shape[1] else np.zeros(12)
            cols.append(v / (np.linalg.norm(v) + 1e-9))
        vec = np.concatenate(cols)
        out.append(vec / (np.linalg.norm(vec) + 1e-9))
    return np.array(out)


def _bar_note_set(bar: Bar) -> Set[Tuple[int, int]]:
    # 8th-note resolution so a note one 16th early/late still matches
    return {(e.slot // 2, p) for e in bar.events for p in e.pitches()}


def similarity(score: Score, chroma: np.ndarray) -> np.ndarray:
    n = len(score.bars)
    audio = _bar_audio_vectors(score, chroma)
    a_sim = np.clip(audio @ audio.T, 0, 1)
    sets = [_bar_note_set(b) for b in score.bars]
    n_sim = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            if sets[i] or sets[j]:
                v = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
            else:
                v = 0.0
            n_sim[i, j] = n_sim[j, i] = v
    sim = 0.5 * a_sim + 0.5 * n_sim
    empty = [i for i, b in enumerate(score.bars) if not b.events]
    sim[empty, :] = 0.0
    sim[:, empty] = 0.0
    return sim


# --------------------------------------------------------------------------- repetitions
def _find_runs(sim: np.ndarray, threshold: float, min_len: int) -> List[Tuple[int, int, int]]:
    n = len(sim)
    runs = []
    for lag in range(1, n):
        d = np.array([sim[i, i + lag] for i in range(n - lag)])
        i = 0
        while i < len(d):
            if d[i] >= threshold:
                j = i
                while j + 1 < len(d) and d[j + 1] >= threshold:
                    j += 1
                if j - i + 1 >= min_len:
                    runs.append((i, i + lag, j - i + 1))
                i = j + 1
            else:
                i += 1
    return runs


def analyze_form(score: Score, an, extra, threshold: float = 0.68, min_run: int = 2) -> Form:
    sim = similarity(score, an.chroma)
    runs = _find_runs(sim, threshold, min_run)
    parent = list(range(len(score.bars)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, length in runs:
        for k in range(length):
            ra, rb = find(a + k), find(b + k)
            if ra != rb:
                parent[rb] = ra
    comp: Dict[int, List[int]] = {}
    for i in range(len(score.bars)):
        comp.setdefault(find(i), []).append(i)
    groups = [sorted(g) for g in comp.values() if len(g) >= 2]
    return Form(sim=sim, groups=groups, runs=runs)


# --------------------------------------------------------------------------- voting
def _slot_time(score: Score, bar: Bar, slot: int) -> float:
    return bar.start + slot * (bar.end - bar.start) / score.slots_per_bar


VOTE_REMOVE_BELOW = 0.6    # remove quiet notes found in less than this share of the repetitions (tuned)


def vote(score: Score, form: Form, an, extra, min_copies: int = 3) -> Tuple[int, int]:
    """Fix notes using repetitions. Returns (removed, added)."""
    act = an.activations["note"]
    fps = an.act_fps
    removed = added = 0
    for group in form.groups:
        bars = [score.bars[i] for i in group if not any(e.tremolo for e in score.bars[i].events)]
        k = len(bars)
        if k < min_copies:
            continue
        sets = [_bar_note_set(b) for b in bars]
        support = Counter(x for s in sets for x in s)
        for b, s in zip(bars, sets):
            # 1) remove notes that only this repetition has
            for e in b.events:
                keep = []
                for n in e.notes:
                    if support[(e.slot // 2, n.pitch)] / k < VOTE_REMOVE_BELOW and n.amp < 0.7:
                        removed += 1
                    else:
                        keep.append(n)
                e.notes = keep
            b.events = [e for e in b.events if e.notes or e.perc]
            # 2) add notes that most repetitions have but this one missed, if the audio shows them
            for (eighth, pitch), cnt in support.items():
                if (eighth, pitch) in s or cnt / k < 0.66:
                    continue
                slot = eighth * 2
                t = _slot_time(score, b, slot)
                f0 = int(t * fps)
                window = act[max(0, f0 - 2):f0 + int(0.15 * fps), pitch - 21] if 21 <= pitch < 109 else []
                if len(window) == 0 or float(np.max(window)) < 0.12:
                    continue
                ev = next((e for e in b.events if e.slot == slot), None)
                if ev is None:
                    ev = Event(slot=slot, notes=[])
                    b.events.append(ev)
                    b.events.sort(key=lambda e: e.slot)
                if len(ev.notes) < len(score.instrument.strings):
                    ev.notes.append(Note(pitch=pitch, amp=0.4))
                    added += 1
    return removed, added


# --------------------------------------------------------------------------- repeat signs
def find_repeats(score: Score, form: Form, threshold: float = 0.8, max_len: int = 8) -> List[Repeat]:
    """Consecutive repetitions that are close enough to be written once with repeat signs."""
    sim = form.sim
    n = len(score.bars)
    reps: List[Repeat] = []
    i = 0
    while i < n:
        found = None
        for L in range(1, max_len + 1):
            if i + 2 * L > n or not any(b.events for b in score.bars[i:i + L]):
                continue
            times = 1
            while i + (times + 1) * L <= n and all(
                    sim[i + k, i + times * L + k] >= threshold for k in range(L)):
                times += 1
            # keep the block that covers the most bars (the shorter one when equal)
            if times >= 2 and L * times >= 3 and (found is None or L * times > found.length * found.times):
                found = Repeat(start_bar=i, length=L, times=times)
        if found:
            reps.append(found)
            i += found.length * found.times
        else:
            i += 1
    return reps


# --------------------------------------------------------------------------- sections
def _technique(bar: Bar) -> str:
    if not bar.events:
        return "rest"
    if any(e.tremolo for e in bar.events):
        return "tremolo"
    if sum(1 for e in bar.events if e.strum) >= max(3, len(bar.events) // 2):
        return "strum"
    return "pick"


HINTS = {"tremolo": "tremolo on the melody, thumb on the bass", "strum": "strummed",
         "pick": "fingerpicked, let ring"}


def _smooth(tech: List[str], radius: int = 4) -> List[str]:
    """Majority vote over neighbouring bars, so one odd bar does not start a new section."""
    out = []
    for i in range(len(tech)):
        window = [t for t in tech[max(0, i - radius):i + radius + 1] if t != "rest"]
        out.append(Counter(window).most_common(1)[0][0] if window else "rest")
    return out


def _technique_blocks(tech: List[str], min_len: int = 6) -> List[Tuple[int, int]]:
    blocks = []
    start = 0
    for i in range(1, len(tech) + 1):
        if i == len(tech) or tech[i] != tech[start]:
            blocks.append([start, i - 1])
            start = i
    # merge blocks that are too short into the previous one (or the next one at the start)
    merged: List[List[int]] = []
    for blk in blocks:
        if merged and blk[1] - blk[0] + 1 < min_len:
            merged[-1][1] = blk[1]
        else:
            merged.append(blk)
    if len(merged) > 1 and merged[0][1] - merged[0][0] + 1 < min_len:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [tuple(b) for b in merged]


def _split_long(sim: np.ndarray, a: int, z: int, max_len: int = 16, phrase: int = 4) -> List[Tuple[int, int]]:
    """Split a long block at its strongest musical changes, on phrase (4-bar) boundaries."""
    if z - a + 1 <= max_len:
        return [(a, z)]
    w = 2
    cands = []
    for i in range(a + phrase, z - phrase + 2, phrase):
        left = sim[i - w:i, i - w:i].mean()
        right = sim[i:i + w, i:i + w].mean()
        cross = sim[i - w:i, i:i + w].mean()
        cands.append((left + right - 2 * cross, i))
    if not cands:
        return [(a, z)]
    vals = np.array([c for c, _ in cands])
    cut_at = sorted(i for c, i in cands if c > max(0.12, vals.mean() + vals.std()))
    bounds = [a] + cut_at + [z + 1]
    return [(x, y - 1) for x, y in zip(bounds[:-1], bounds[1:]) if y > x]


def label_sections(score: Score, form: Form, same: float = 0.5) -> List[Section]:
    n = len(score.bars)
    if n == 0:
        return []
    tech = _smooth([_technique(b) for b in score.bars])
    segs: List[Tuple[int, int]] = []
    for a, z in _technique_blocks(tech):
        segs += _split_long(form.sim, a, z)

    def seg_sim(s1, s2):
        """Similarity of two sections at their best alignment (shifted by up to 3 bars)."""
        best = 0.0
        for shift in range(-3, 4):
            pairs = [(i, i - s1[0] + s2[0] + shift) for i in range(s1[0], s1[1] + 1)]
            pairs = [(i, j) for i, j in pairs if s2[0] <= j <= s2[1]]
            if len(pairs) >= 4:
                best = max(best, float(np.mean([form.sim[i, j] for i, j in pairs])))
        return best

    labels: List[str] = []
    for i, sg in enumerate(segs):
        lab = None
        for j in range(i):
            if tech[segs[j][0]] == tech[sg[0]] and seg_sim(segs[j], sg) >= same:
                lab = labels[j]
                break
        if lab is None:
            used = sorted(set(labels))
            lab = chr(ord("A") + len(used)) if len(used) < 26 else "Z"
        labels.append(lab)
    # neighbouring sections that got the same letter are one section
    merged_segs: List[List[int]] = []
    merged_labels: List[str] = []
    for sg, lab in zip(segs, labels):
        if merged_labels and merged_labels[-1] == lab:
            merged_segs[-1][1] = sg[1]
        else:
            merged_segs.append([sg[0], sg[1]])
            merged_labels.append(lab)
    segs, labels = [tuple(x) for x in merged_segs], merged_labels
    count = Counter(labels)
    out: List[Section] = []
    for i, ((a, z), lab) in enumerate(zip(segs, labels)):
        name = lab
        short = z - a + 1 <= 6
        if len(segs) > 2 and count[lab] == 1 and short:
            if i == 0:
                name = "Intro"
            elif i == len(segs) - 1:
                name = "Outro"
        techs = Counter(t for t in tech[a:z + 1] if t != "rest")
        hint = HINTS.get(techs.most_common(1)[0][0], "") if techs else ""
        if out and out[-1].note == hint:
            hint = ""  # same playing style as the section before: no need to repeat the hint
        out.append(Section(name=name, start_bar=a, end_bar=z, note=hint))
    # letters in order of appearance after renaming (A, B, C ... without gaps)
    letters = {}
    for sec in out:
        if len(sec.name) == 1:
            letters.setdefault(sec.name, chr(ord("A") + len(letters)))
            sec.name = letters[sec.name]
    return out


# --------------------------------------------------------------------------- titles
_NOISE = r"(ukulele|uke|cover|covers|tab|tabs|tutorial|lesson|chords|fingerstyle|instrumental|solo|" \
         r"official|video|audio|lyrics?|hd|hq|4k|live|acoustic|version|arrangement|easy|beginner|" \
         r"play[- ]?along|how to play|tenor|baritone|soprano|concert)"


def clean_title(title: str) -> str:
    """Tidy a video/file title: 'Hey Jude (Beatles Ukulele Cover)' -> 'Hey Jude (Beatles)'."""
    t = title.strip()
    t = re.sub(r"^[0-9a-f]{8}-", "", t)                     # upload id prefixes like '1a2b3c4d-'
    t = re.sub(r"[_]+", " ", t)
    t = re.sub(r"\s*([(\[])", r" \1", t)                    # 'Dich(Rammstein)' -> 'Dich (Rammstein)'
    t = re.sub(r"([)\]])(?=\w)", r"\1 ", t)

    def tidy_bracket(m):
        inner = re.sub(rf"\b{_NOISE}\b", " ", m.group(2), flags=re.I)
        inner = re.sub(r"[-|:,/]+", " ", inner)
        inner = re.sub(r"\s+", " ", inner).strip()
        return f" ({inner})" if inner else ""

    t = re.sub(r"\s*([(\[])([^)\]]*)[)\]]", tidy_bracket, t)
    # trailing "| ..." or " - Ukulele Cover" parts
    t = re.sub(r"\s*[|•]\s*.*$", "", t)
    # trailing noise words: after a separator (" - Ukulele Tutorial") or two or more in a row ("Solo Ukulele")
    t = re.sub(rf"\s*[-–:]\s*(\b{_NOISE}\b\s*)+$", "", t, flags=re.I)
    t = re.sub(rf"(\s+\b{_NOISE}\b){{2,}}\s*$", "", t, flags=re.I)
    t = re.sub(r"\s+\b(hd|hq|4k|1080p|720p)\s*$", "", t, flags=re.I)   # video quality tags
    t = re.sub(r"\s+", " ", t).strip(" -–:|")
    return t or title.strip()
