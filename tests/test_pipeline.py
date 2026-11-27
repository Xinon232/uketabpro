"""End-to-end on a synthesized plucked-string recording with a known melody."""

import json
import wave

import numpy as np

from uketabpro.model import Score
from uketabpro.pipeline import Options, transcribe

from .conftest import SR, render


def _write_wav(path, y):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())


def test_end_to_end_recovers_melody(tmp_path, melody):
    wav = tmp_path / "song.wav"
    _write_wav(wav, render(melody, tempo=100))
    res = transcribe(str(wav), tmp_path / "out", Options(formats=["json", "txt", "musicxml"]), log=lambda m: None)
    sc = Score.from_dict(json.loads(res.files["json"].read_text()))
    assert 85 <= sc.tempo <= 115
    # collect detected (absolute 8th position, top pitch)
    detected = {}
    for bi, b in enumerate(sc.bars):
        for e in b.events:
            if e.slot % 2 == 0:
                detected.setdefault(bi * 8 + e.slot // 2, max(e.pitches()))
    expected = [max(p) for _, p in melody]
    # allow the bar grid to start at a different bar (leading silence) - find the best alignment
    best = 0
    for shift in range(-8, 9):
        hits = sum(1 for i, p in enumerate(expected) if detected.get(i + shift) == p)
        best = max(best, hits)
    assert best >= 0.75 * len(expected), f"only {best}/{len(expected)} melody notes recovered"
    for b in sc.bars:
        for e in b.events:
            for n in e.notes:
                assert n.string is not None and n.fret is not None
    assert res.files["txt"].read_text().count("|") > 10
