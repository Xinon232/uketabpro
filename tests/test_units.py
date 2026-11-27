import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from uketabpro.fretting import assign_frets
from uketabpro.model import INSTRUMENTS, Bar, Event, Note, Repeat, Score, Section, midi_name, name_to_midi
from uketabpro.render.common import chord_shape, printed_layout, split_duration
from uketabpro.render.lilypond import to_lilypond
from uketabpro.render.musicxml import to_musicxml
from uketabpro.render.text import to_text
from uketabpro.structure import find_repeats

UKE = INSTRUMENTS["ukulele"]


def make_bar(i, spec, chords=()):
    evs = [Event(slot=s, notes=[Note(pitch=p) for p in ps]) for s, ps in spec]
    return Bar(index=i, start=i * 2.0, end=(i + 1) * 2.0, events=evs, chords=list(chords))


def test_note_names_roundtrip():
    for p in range(48, 90):
        assert name_to_midi(midi_name(p)) == p
    assert name_to_midi("Bb4") == 70 and name_to_midi("F#3") == 54


@pytest.mark.parametrize("pos,length", [(0, 16), (0, 12), (2, 6), (1, 3), (5, 11), (3, 1), (0, 7), (6, 10)])
def test_split_duration_respects_beats(pos, length):
    segs = split_duration(pos, length)
    assert sum(segs) == length
    p = pos
    for d in segs:
        assert d in (1, 2, 3, 4, 6, 8, 12, 16)
        if p % 4:  # off-beat values never cross the next beat
            assert p % 4 + d <= 4
        p += d


def test_fretting_is_playable_and_prefers_open_position():
    # Dm chord, then a C-major scale fragment
    bars = [make_bar(0, [(0, [62, 65, 69]), (4, [72]), (8, [74]), (12, [76])])]
    assign_frets(bars, UKE)
    opens = [p for _, p in UKE.strings]
    for e in bars[0].events:
        strings = [n.string for n in e.notes]
        assert len(set(strings)) == len(strings), "two notes on one string"
        for n in e.notes:
            assert opens[n.string] + n.fret == n.pitch
            assert 0 <= n.fret <= UKE.max_fret
    dm = {midi_name(n.pitch): (n.string, n.fret) for n in bars[0].events[0].notes}
    assert dm["F4"] == (2, 1) and dm["D4"] == (1, 2)  # the usual open Dm shape


def test_fretting_drops_unplayable_notes():
    bars = [make_bar(0, [(0, [60, 61, 62, 63, 64])])]  # five notes, four strings
    assign_frets(bars, UKE)
    assert len(bars[0].events[0].notes) <= 4


def test_chord_shapes_standard():
    assert chord_shape("C", UKE) == (0, 0, 0, 3)
    assert chord_shape("Am", UKE) == (2, 0, 0, 0)
    assert chord_shape("F", UKE) == (2, 0, 1, 0)
    assert chord_shape("G7", UKE) == (0, 2, 1, 2)


def _score(repeats=()):
    bars = [make_bar(i, [(0, [60, 64, 67]), (4, [72]), (6, [74]), (8, [76]), (12, [79])],
                     chords=[(0, "C"), (8, "Am")]) for i in range(6)]
    bars[5].events = [Event(slot=0, notes=[Note(pitch=69)], tremolo=True), Event(slot=8, notes=[Note(pitch=72)], tremolo=True)]
    sc = Score(title='Test "Song"', instrument_key="ukulele", tempo=90, beats_per_bar=4, key="C major", bars=bars,
               sections=[Section("Intro", 0, 1, "let ring")], repeats=list(repeats), source="test.wav")
    assign_frets(sc.bars, UKE)
    return sc


def test_find_repeats_and_layout():
    sc = _score()
    reps = find_repeats(sc.bars)
    assert reps and reps[0].start_bar == 0 and reps[0].length * reps[0].times <= 5
    sc.repeats = reps
    layout = printed_layout(sc)
    assert layout[0] == ("repeat_start", reps[0].times)
    assert sum(1 for k, _ in layout if k == "bar") == len(sc.bars) - reps[0].length * (reps[0].times - 1)


def test_renderers_produce_valid_output():
    sc = _score([Repeat(0, 1, 3)])
    ly = to_lilypond(sc)
    assert "\\repeat volta 3" in ly and "\\tabFullNotation" in ly and 'Test \\"Song\\"' in ly
    root = ET.fromstring(to_musicxml(sc).split("\n", 2)[2])
    measures = root.findall(".//measure")
    assert len(measures) == 4  # 6 bars, first 3 written once inside a repeat
    for m in measures:  # every measure adds up to a full 4/4 bar
        total = 0
        for n in m.findall("note"):
            if n.find("chord") is None:
                total += int(n.find("duration").text)
        assert total == 16
    txt = to_text(sc)
    assert "|:" in txt or ":|" in txt
    assert json.loads(json.dumps(sc.to_dict()))["title"] == 'Test "Song"'
    assert Score.from_dict(sc.to_dict()).bars[0].events[0].notes[0].fret is not None
