"""Playing feel in ukulele recordings: hammer-ons/pull-offs and swing; the tuning is the player's choice."""

import wave

import numpy as np
import pytest

from uketabpro.analysis import HOP, detect_legato, detect_notes, detect_swing
from uketabpro.model import INSTRUMENTS

from .conftest import SR, midi_hz

UKE = INSTRUMENTS["ukulele"]


def _tone(p0, p1, dur, change, seed):
    """A picked note (noise burst + harmonics); the pitch moves to p1 at `change` without a new attack."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    f = np.where(t < change, midi_hz(p0), midi_hz(p1))
    ph = 2 * np.pi * np.cumsum(f) / SR
    out = sum((1 / k) * np.exp(-t * (2.5 + 1.5 * k)) * np.sin(k * ph) for k in range(1, 9))
    return out * np.minimum(1, t / 0.004) + 0.6 * rng.normal(0, 1, len(t)) * np.exp(-t / 0.006)


@pytest.fixture(scope="module")
def legato_tune():
    """Pairs of 8th notes at 100 BPM; every third pair is a hammer-on or pull-off, the rest are picked."""
    q, t = 0.3, 0.5
    pitches = [72, 74, 76, 77, 79, 76, 74, 72, 69, 71, 72, 74, 76, 79, 77, 76] * 3
    y = np.zeros(int((t + len(pitches) * q + 1) * SR))
    truth = []
    for i in range(0, len(pitches), 2):
        a, b = pitches[i], pitches[i + 1]
        if (i // 2) % 3 == 0:
            s = _tone(a, b, 2 * q, q, i)
            truth.append(t + q)
        else:
            s = np.concatenate([_tone(a, a, q, 9, i), _tone(b, b, q, 9, i + 1)])
        n = int(t * SR)
        y[n:n + len(s)] += s[: len(y) - n]
        t += 2 * q
    return (0.8 * y / np.abs(y).max()).astype(np.float32), truth


def test_hammer_ons_and_pull_offs_are_found(legato_tune):
    import librosa

    y, truth = legato_tune
    notes, act, fps = detect_notes(y, UKE)
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    marks = detect_legato(y, notes, act, fps, env, UKE)
    flagged = [x.start for x in notes if id(x) in marks]
    hits = sum(any(abs(f - t) < 0.06 for f in flagged) for t in truth)
    assert hits >= len(truth) - 1
    assert len(flagged) - hits <= 1                   # picked notes are not marked


def test_hammer_ons_are_written_on_one_string(tmp_path, legato_tune):
    from uketabpro.pipeline import Options, transcribe

    y, _ = legato_tune
    src = tmp_path / "legato.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((y * 32767).astype("<i2").tobytes())
    out = tmp_path / "out"
    res = transcribe(str(src), out, Options(formats=["txt", "musicxml"]), log=lambda m: None)
    order = [e for b in res.score.bars for e in sorted(b.events, key=lambda e: e.slot)]
    pairs = [(a, b) for a, b in zip(order, order[1:]) if b.tech]
    assert len(pairs) >= 5
    for a, b in pairs:
        assert b.tech in ("h", "p")
        src_note = next(n for n in a.notes if n.string == b.notes[0].string)
        assert (b.tech == "h") == (b.notes[0].fret > src_note.fret)
    xml = res.files["musicxml"].read_text()
    assert "hammer-on" in xml and "pull-off" in xml
    res2 = transcribe(str(src), out, Options(formats=["txt"], legato=False), log=lambda m: None)
    assert not any(e.tech for b in res2.score.bars for e in b.events)


def _onsets(times):
    return [RawNoteT(t) for t in times]


class RawNoteT:
    def __init__(self, t):
        self.start, self.end, self.pitch, self.amp = t, t + 0.2, 72, 0.5


def test_swing_is_told_apart_from_straight_eighths():
    beat = 0.6                                         # 100 BPM
    swung = [b * beat + o for b in range(32) for o in (0, beat * 2 / 3)]
    straight = [b * beat + o for b in range(32) for o in (0, beat / 2)]
    jitter = np.random.default_rng(0).normal(0, 0.008, 64)
    assert detect_swing(_onsets(np.array(swung) + jitter), 100)
    assert not detect_swing(_onsets(np.array(straight) + jitter), 100)
    # quarter notes only: nothing to swing
    assert not detect_swing(_onsets([b * beat for b in range(32)]), 100)


def test_low_g_tuning_is_used_when_chosen():
    """The tuning is set by the player: low G arrangements may use the low string, high G ones never go below C4."""
    from uketabpro import arrange as AR
    from .test_arrange import EB_CHORDS, EB_TUNE, band_song

    y, _ = band_song(EB_CHORDS, EB_TUNE)
    low = INSTRUMENTS["ukulele-lowg"]
    for inst in (UKE, low):
        bars, _ = AR.arrange(y, inst, style="fingerstyle", log=lambda m: None)
        pitches = [n.pitch for b in bars for e in b.events for n in e.notes]
        assert min(pitches) >= inst.lowest
        if inst is UKE:
            assert min(pitches) >= 60
        for b in bars:
            for e in b.events:
                for n in e.notes:
                    assert n.pitch == inst.strings[n.string][1] + n.fret
