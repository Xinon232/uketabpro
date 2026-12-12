"""'Any music' mode: arranging a band/piano/singer recording for ukulele."""

import wave

import numpy as np
import pytest

from uketabpro import arrange as AR
from uketabpro.model import INSTRUMENTS

from .conftest import SR, midi_hz, pluck

UKE = INSTRUMENTS["ukulele"]
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _voice(freq, dur):
    """Sung-like tone: soft attack, vibrato, smooth release (unlike a plucked string)."""
    t = np.arange(int(dur * SR)) / SR
    f = freq * (1 + 0.012 * np.minimum(1, t / 0.25) * np.sin(2 * np.pi * 5.6 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    out = sum(np.sin(k * ph) / k for k in range(1, 8) if k * freq < SR / 2.3)
    return out * np.clip(np.minimum(t / 0.04, (dur - t) / 0.06), 0, 1)


def band_song(chords, melody, tempo=80, lead=0.5):
    """Piano chords on every beat + bass + a sung melody. chords: one per bar; melody: (beat, midi, beats)."""
    q = 60 / tempo
    y = np.zeros(int((lead + len(chords) * 4 * q + 1.5) * SR))

    def add(sig, t, gain):
        a = int(t * SR)
        y[a:a + len(sig)] += gain * sig[: len(y) - a]

    for b, ch in enumerate(chords):
        minor = ch.endswith("m")
        root = NAMES.index(ch.rstrip("m"))
        pcs = [root, root + (3 if minor else 4), root + 7]
        add(pluck(midi_hz(36 + root), 4 * q), lead + b * 4 * q, 0.5)
        for beat in range(4):
            for pc in pcs:
                add(pluck(midi_hz(52 + (pc - 4) % 12), q * 0.95), lead + (b * 4 + beat) * q, 0.15)
    truth = []
    for beat, p, d in melody:
        t = lead + beat * q
        add(_voice(midi_hz(p), d * q * 0.97), t, 0.35)
        truth.append((t, p))
    y /= np.abs(y).max()
    return (0.8 * y).astype(np.float32), truth


EB_CHORDS = ["Eb", "Bb", "Cm", "Ab", "Eb", "Cm", "Ab", "Bb"]
EB_TUNE = [(0, 70, 1), (1, 75, 1), (2, 74, 1), (3, 75, 1), (4, 77, 2), (6, 74, 2), (8, 72, 1), (9, 70, 1),
           (10, 72, 1), (11, 74, 1), (12, 75, 4), (16, 79, 1.5), (17.5, 77, 0.5), (18, 75, 1), (19, 74, 1),
           (20, 72, 2), (22, 70, 2), (24, 68, 1), (25, 70, 1), (26, 72, 1), (27, 74, 1), (28, 75, 4)]


@pytest.fixture(scope="module")
def eb_song():
    return band_song(EB_CHORDS, EB_TUNE)


def test_labels_and_shapes():
    assert AR.transpose_label("Eb", -3) == "C"
    assert AR.transpose_label("Bbm7", 2) == "Cm7"
    assert AR.transpose_label("B", 1) == "C"
    v = AR.melody_voicing(72, "C", UKE)       # C5 on top of a C chord
    assert max(n.pitch for n in v) == 72 and len(v) >= 2
    assert all(n.pitch % 12 in (0, 4, 7) for n in v)


def test_easiest_key_helper():
    # (helper only: arrangements always keep the song's key)
    semis, octv = AR.choose_transposition([70, 75, 77, 72], ["Eb", "Bb", "Cm", "Ab"], UKE, "chordmelody")
    new = {AR.transpose_label(c, semis) for c in ["Eb", "Bb", "Cm", "Ab"]}
    assert new <= {"C", "G", "Am", "F", "D", "A", "Bm", "Em", "Dm"}


@pytest.mark.parametrize("style", ["chords", "melody", "chordmelody", "fingerstyle"])
def test_arrangement_of_a_band_recording(eb_song, style):
    y, truth = eb_song
    bars, info = AR.arrange(y, UKE, style=style, log=lambda m: None)
    assert info["original_key"] == ("Eb", "major")
    assert info["beats_per_bar"] == 4 and abs(info["tempo"] - 80) < 5
    # chords of the recording (before transposition), one per bar
    got = [c[0][1] for c in info["chords_original"][: len(EB_CHORDS)]]
    assert sum(g.rstrip("7") == t for g, t in zip(got, EB_CHORDS)) >= 7
    # melody notes found at the right time and pitch
    mel = info["melody"]
    hits = sum(any(abs(x.start - t) < 0.09 and x.pitch == p for x in mel) for t, p in truth)
    assert hits >= 0.8 * len(truth)
    # every event is playable on the ukulele
    for b in bars:
        for e in b.events:
            assert all(UKE.lowest <= n.pitch <= UKE.highest for n in e.notes)
    if style == "chords":
        assert all(e.strum for b in bars[:-1] for e in b.events)      # the last bar is the (rolled) ending
    if style == "melody":
        assert all(len(e.notes) == 1 for b in bars for e in b.events)
    if style == "fingerstyle":
        evs = [e for b in bars for e in b.events]
        # the picked accompaniment keeps moving while the tune holds long notes: most 8ths are played
        assert len(evs) >= 0.7 * len(bars) * 8
        for e in evs:
            fretted = [n.fret for n in e.notes if n.fret]
            assert not fretted or max(fretted) - min(fretted) <= 3          # one hand position
            assert len({n.string for n in e.notes}) == len(e.notes)        # one note per string
            mel = [n for n in e.notes if n.amp > 0.6]
            if mel:                                                         # the tune is the top note
                assert mel[0].pitch == max(n.pitch for n in e.notes)


def test_pipeline_any_music_mode(tmp_path, eb_song):
    from uketabpro.model import Score
    from uketabpro.pipeline import Options, transcribe

    y, _ = eb_song
    src = tmp_path / "band.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((y * 32767).astype("<i2").tobytes())
    res = transcribe(str(src), tmp_path / "out", Options(mode="arrange", style="chordmelody",
                                                         formats=["json", "txt", "musicxml"]), log=lambda m: None)
    sc = res.score
    assert sc.arrangement == "chord-melody"
    assert sc.key == "Eb major" and not any("capo" in w for w in res.warnings)   # the key is always kept
    assert all(n.fret is not None for b in sc.bars for e in b.events for n in e.notes)
    assert Score.from_dict(sc.to_dict()).arrangement == "chord-melody"
    assert "arrangement" in res.files["txt"].read_text()
    with pytest.raises(ValueError, match="mode"):
        transcribe(str(src), tmp_path / "out", Options(mode="piano"), log=lambda m: None)


def test_chord_spelling_follows_the_key():
    from uketabpro.analysis import spell
    from uketabpro.render.common import chord_shape

    assert spell("C#", ("C#", "major")) == "Db" and spell("F#m7", ("C#", "major")) == "Gbm7"
    assert spell("Ab", ("E", "major")) == "G#" and spell("F#", ("D", "major")) == "F#"
    assert chord_shape("Db", UKE) == chord_shape("C#", UKE)


def test_easiest_key_helper_capo_one_song():
    # Db Fm Gb Ab (Brooklyn Baby, played as C Em F G with a capo on fret 1)
    chords = ["Db"] * 30 + ["Fm"] * 20 + ["Gb"] * 25 + ["Ab"] * 15
    chords = [c.replace("Db", "C#").replace("Gb", "F#") for c in chords]
    semis, _ = AR.choose_transposition([], chords, UKE, "chords")
    assert semis == -1


def test_picking_patterns_fit_the_song():
    from uketabpro.fingerstyle import PATTERNS, choose_pattern

    assert choose_pattern(3, 90) in ("arpeggio3", "waltz") and choose_pattern(4, 70) == "arpeggio"
    assert choose_pattern(4, 150) == "pinch"
    assert all(len(PATTERNS[choose_pattern(b, t)]) == 2 * b for b in (3, 4) for t in (60, 100, 150))


def test_textures_follow_the_loudness_of_sections():
    from uketabpro.arrange import choose_textures

    grid = [(b * 2.0, b * 2.0 + np.arange(16) * 0.125) for b in range(24)]
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, int(48 * SR)).astype(np.float32)
    level = np.repeat([0.05] * 8 + [0.2] * 8 + [0.8] * 8, int(2 * SR))
    tex = choose_textures(y * level[: len(y)], grid, tempo=100)
    assert tex[:5] == ["sparse"] * 5 and tex[10:14] == ["pick"] * 4 and tex[-4:] == ["strum"] * 4
    assert choose_textures(y * 0.3, grid, tempo=100) == ["pick"] * 24       # even loudness: one texture


def test_hammer_ons_pull_offs_and_slides_are_written(tmp_path):
    from uketabpro.fingerstyle import arrange_fingerstyle
    from uketabpro.model import Bar, Score
    from uketabpro.render.lilypond import to_lilypond
    from uketabpro.render.musicxml import to_musicxml
    from uketabpro.render.text import to_text

    # A string: C5 (3) -> D5 (5) quick step up, then back down: hammer-on and pull-off
    melody = {0: (72, 2), 3: (72, 4), 4: (74, 6), 6: (72, 8)}
    evs = arrange_fingerstyle(melody, ["C"] * 16, 4, 90, UKE)
    techs = [evs[g].tech for g in sorted(evs) if evs[g].tech]
    assert "h" in techs or "p" in techs
    for g in sorted(evs):
        if evs[g].tech:
            assert len(evs[g].notes) == 1                     # the target note is not picked with others
    bars = [Bar(index=0, start=0, end=2.6, events=[], chords=[(0, "C")]),
            Bar(index=1, start=2.6, end=5.3, events=[], chords=[(0, "C")])]
    for g, ev in sorted(evs.items()):
        ev.slot = 2 * (g % 8)
        bars[g // 8].events.append(ev)
    sc = Score(title="t", instrument_key="ukulele", tempo=90, beats_per_bar=4, key="C major", bars=bars)
    ly, xml, txt = to_lilypond(sc), to_musicxml(sc), to_text(sc)
    assert '\\tiny "H"' in ly or '\\tiny "P"' in ly
    assert "hammer-on" in xml or "pull-off" in xml
    assert any(f"{c}{d}" in txt for c in "hp" for d in "0123456789")
