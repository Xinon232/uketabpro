"""Regression tests for bugs found by running real and synthetic recordings."""

import wave

import numpy as np
import pytest

from uketabpro import analysis as A
from uketabpro.media import MediaError, decode_audio
from uketabpro.model import INSTRUMENTS

from .conftest import SR, render

UKE = INSTRUMENTS["ukulele"]


def _wav(path, y, sr=SR):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return path


# ---------------------------------------------------------------- unreadable / empty input
def test_silent_file_is_rejected(tmp_path):
    with pytest.raises(MediaError, match="silent"):
        decode_audio(_wav(tmp_path / "s.wav", np.zeros(SR * 5)))


def test_too_short_file_is_rejected(tmp_path):
    with pytest.raises(MediaError, match="too short"):
        decode_audio(_wav(tmp_path / "s.wav", 0.5 * np.sin(np.arange(SR) * 0.05)))


def test_garbage_file_is_rejected(tmp_path):
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a media file")
    with pytest.raises(MediaError, match="can be read"):
        decode_audio(p)


# ---------------------------------------------------------------- tempo / meter
def test_fast_sixteenths_tempo(tmp_path):
    # 16th-note arpeggios at 140 BPM used to be tracked as 112 BPM
    ev = [(k * 0.25, [[60, 67, 64, 69][k % 4]], 0.7 if k % 4 == 0 else 0.45) for k in range(64)]
    y = render(ev, tempo=140, bars=4)
    an, bars, extra = A.analyze(y, UKE, beats_per_bar=4, log=lambda m: None)
    assert abs(an.tempo - 140) / 140 < 0.06
    # (with perfectly even, accent-free 16ths the bar line can legitimately fall one 16th early, so the
    # exact bar count is not checked here)
    assert 4 <= len(bars) <= 5
    assert not any(e.tremolo for b in bars for e in b.events)  # fast let-ring picking is not tremolo


def test_waltz_is_detected_as_three_four():
    chords = [[60, 64, 67], [57 + 12, 60, 64], [62, 65, 69], [55 + 12, 62, 65]] * 2
    ev = []
    for b, ch in enumerate(chords):
        ev += [(b * 3, [ch[0]]), (b * 3 + 1, ch[1:]), (b * 3 + 2, ch[1:])]
    y = render(ev, tempo=96, bars=6)
    an, bars, extra = A.analyze(y, UKE, beats_per_bar=0, log=lambda m: None)
    assert extra["beats_per_bar"] == 3


# ---------------------------------------------------------------- clean-up / techniques / key
def test_quiet_octave_is_overtone_but_equal_octave_is_kept():
    n = lambda p, a: A.RawNote(1.0, 1.5, p, a)  # noqa: E731
    q = {(0, 0): [n(65, 0.7), n(77, 0.4)], (0, 4): [n(60, 0.6), n(72, 0.55)]}
    out = A.cleanup(q, [x for g in q.values() for x in g], UKE, min_amp=0.2)
    assert [x.pitch for x in out[(0, 0)]] == [65]                 # F5 at 57% of F4: overtone
    assert sorted(x.pitch for x in out[(0, 4)]) == [60, 72]       # C4 + C5 (a C chord): real


def test_short_busy_passages_are_not_tremolo():
    grid = [(b * 2.0, b * 2.0 + np.arange(16) * 0.125) for b in range(10)]
    notes = []
    for b in list(range(2, 4)) + list(range(5, 10)):              # a 2-bar and a 5-bar busy stretch
        for k in range(40):
            notes.append(A.RawNote(b * 2.0 + k * 0.05, b * 2.0 + k * 0.05 + 0.1, 74 if k % 2 else 62, 0.6))
    flags = A.tremolo_bars(notes, grid)
    assert not any(flags[2:4]) and all(flags[5:10])


def test_key_uses_chords_to_break_ties():
    chroma = np.zeros((12, 100))
    for pc in (0, 2, 4, 5, 7, 9):        # notes shared by C major and D minor
        chroma[pc] = 1.0
    chroma[10] = 0.4                      # a little Bb (from the Gm chord)
    chords = [[(0, "Dm")], [(0, "Am")], [(0, "Gm")], [(0, "F")], [(0, "Dm")]]
    assert A.refine_key(chroma, chords) == ("D", "minor")


# ---------------------------------------------------------------- links
def test_download_from_link_and_404_message(tmp_path, melody):
    """A media link goes through yt-dlp (same path as YouTube) and produces a tab."""
    import functools
    import http.server
    import threading

    from uketabpro.pipeline import Options, transcribe

    site = tmp_path / "site"
    site.mkdir()
    _wav(site / "song.wav", render(melody, tempo=100))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/song.wav"
        res = transcribe(url, tmp_path / "out", Options(formats=["json"]), log=lambda m: None)
        assert res.files["json"].exists() and len(res.score.bars) >= 3
        with pytest.raises(MediaError, match="Could not download"):
            transcribe(url.replace("song.wav", "missing.wav"), tmp_path / "out", Options(formats=["json"]),
                       log=lambda m: None)
    finally:
        server.shutdown()


# ---------------------------------------------------------------- song form features
def test_title_cleanup():
    from uketabpro.songform import clean_title

    assert clean_title("Ohne Dich(Rammstein)Solo Ukulele") == "Ohne Dich (Rammstein)"
    assert clean_title("Hey Jude (Beatles Ukulele Cover)") == "Hey Jude (Beatles)"
    assert clean_title("Riptide - Vance Joy | Ukulele Tutorial") == "Riptide - Vance Joy"
    assert clean_title("Wonderwall - Ukulele Cover") == "Wonderwall"
    assert clean_title("Tabs and Chords") == "Tabs and Chords"          # real words are kept
    assert clean_title("Hallelujah Solo") == "Hallelujah Solo"


def test_voting_removes_one_off_notes_and_repeats_are_found():
    from types import SimpleNamespace

    from uketabpro import songform
    from uketabpro.model import Bar, Event, Note, Score

    def bar(i, extra=None):
        evs = [Event(slot=0, notes=[Note(60, amp=0.6)]), Event(slot=4, notes=[Note(64, amp=0.6)]),
               Event(slot=8, notes=[Note(67, amp=0.6)]), Event(slot=12, notes=[Note(72, amp=0.6)])]
        if extra:
            evs.append(Event(slot=extra, notes=[Note(61, amp=0.3)]))   # stray quiet note
            evs.sort(key=lambda e: e.slot)
        return Bar(index=i, start=i * 2.0, end=(i + 1) * 2.0, events=evs)

    bars = [bar(0), bar(1, extra=6), bar(2), bar(3), bar(4)]
    sc = Score(title="t", instrument_key="ukulele", tempo=120, beats_per_bar=4, key="C major", bars=bars)
    frames = int(12 * 22050 / 512)
    chroma = np.zeros((12, frames))
    chroma[[0, 4, 7]] = 1.0
    an = SimpleNamespace(chroma=chroma, activations={"note": np.zeros((2000, 88))}, act_fps=86.0)
    form = songform.analyze_form(sc, an, {})
    assert any(len(g) >= 3 for g in form.groups)
    removed, added = songform.vote(sc, form, an, {})
    assert removed == 1 and all(61 not in e.pitches() for e in sc.bars[1].events)
    reps = songform.find_repeats(sc, songform.analyze_form(sc, an, {}))
    assert reps and reps[0].times >= 3


# ---------------------------------------------------------------- chucks and knocks
def test_chucks_are_found_and_plain_playing_has_none(melody):
    from uketabpro.analysis import analyze

    rng = np.random.default_rng(1)
    plain = render(melody, tempo=100)
    _, bars, _ = analyze(plain, UKE, beats_per_bar=4, log=lambda m: None)
    assert not any(e.perc for b in bars for e in b.events)

    # the same song with a chuck (short burst of bright noise) instead of the notes on beat 2 of every bar
    chuck_beats = [bar * 4 + 1 for bar in range(4)]
    y = render([(b, p) for b, p in melody if b not in chuck_beats], tempo=100)
    q = 60 / 100
    n = int(0.04 * SR)
    burst = rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.008 * SR))
    burst = np.diff(burst, prepend=0)                     # emphasise high frequencies
    mute_len = int(0.28 * SR)
    for bar in range(4):
        a = int((0.5 + (bar * 4 + 1) * q) * SR)
        # a real chuck mutes the strings that were ringing, then makes a short noisy click
        y[a:a + mute_len] *= np.exp(-np.arange(mute_len) / (0.006 * SR))
        y[a:a + n] += 0.9 * burst / np.abs(burst).max()
    y = (y / np.abs(y).max() * 0.8).astype(np.float32)
    _, bars, _ = analyze(y, UKE, beats_per_bar=4, log=lambda m: None)
    chucks = [e for b in bars for e in b.events if e.perc == "chuck"]
    assert 3 <= len(chucks) <= 5
