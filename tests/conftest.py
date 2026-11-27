import numpy as np
import pytest

SR = 22050


def pluck(freq: float, dur: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Plucked-string tone: harmonics with a short attack and faster decay for higher partials."""
    t = np.arange(int(dur * sr)) / sr
    out = np.zeros_like(t)
    for k in range(1, 9):
        if k * freq > sr / 2.2:
            break
        out += (1.0 / k) * np.exp(-t * (2.5 + 1.5 * k)) * np.sin(2 * np.pi * k * freq * t)
    attack = np.minimum(1.0, t / 0.004)
    return out * attack


def midi_hz(p: int) -> float:
    return 440.0 * 2 ** ((p - 69) / 12)


def render(events, tempo=100.0, sr=SR, bars=4, lead=0.5):
    """events: list of (beat position in quarters, [midi pitches]) or (beat, [pitches], loudness).

    Like a real string, a note stops when the same pitch is played again.
    """
    q = 60.0 / tempo
    total = lead + bars * 4 * q + 1.0
    y = np.zeros(int(total * sr))
    starts = {}
    for beat, pitches, *rest in events:
        for p in pitches:
            starts.setdefault(p, []).append(beat)
    for k, (beat, pitches, *rest) in enumerate(events):
        amp = rest[0] if rest else 0.5
        start = int((lead + beat * q) * sr)
        for j, p in enumerate(pitches):
            later = [b for b in starts[p] if b > beat]
            dur = min(1.2, (later[0] - beat) * q) if later else 1.2
            s = pluck(midi_hz(p), dur, sr, seed=k * 7 + j) * amp
            fade = min(len(s), int(0.01 * sr))
            s[len(s) - fade:] *= np.linspace(1, 0, fade)
            end = min(len(y), start + len(s))
            y[start:end] += s[: end - start]
    y /= np.max(np.abs(y)) + 1e-9
    return (y * 0.8).astype(np.float32)


@pytest.fixture
def melody():
    # C major arpeggio melody on eighths, 4 bars of 4/4, with a bass note each bar
    pitches = [72, 76, 79, 76, 72, 76, 79, 76,
               74, 77, 81, 77, 74, 77, 81, 77,
               71, 74, 79, 74, 71, 74, 79, 74,
               72, 76, 79, 84, 79, 76, 72, 67]
    ev = []
    for i, p in enumerate(pitches):
        notes = [p]
        if i % 8 == 0:
            notes.append(60 if i < 8 or i >= 24 else 62 if i < 16 else 67)
        ev.append((i * 0.5, notes))
    return ev
