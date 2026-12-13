"""'Any music' extras: difficulty, ending, swing patterns, fills, campanella, low-G bass, expression,
varied repeats, intro riff and richer chords - each one a switch, the recommended set on by default."""

import numpy as np
import pytest

from uketabpro import arrange as AR
from uketabpro.fingerstyle import _finger_line, arrange_fingerstyle, choose_pattern
from uketabpro.model import EXTRAS, INSTRUMENTS, ArrangeExtras, Bar, Event, Note, Score

UKE = INSTRUMENTS["ukulele"]
LOWG = INSTRUMENTS["ukulele-lowg"]


def _ex(**kw):
    """All extras off except the ones given (to test one at a time)."""
    base = {name: False for name, *_ in EXTRAS}
    base.update(kw)
    return ArrangeExtras(**base)


# a tune with rests between phrases (bars of 4/4 in 8ths): phrase, 4 eighths rest, phrase ...
PHRASES = {0: (72, 2), 2: (74, 4), 4: (76, 6), 8: (79, 10), 10: (77, 12),
           16: (76, 18), 18: (74, 20), 20: (72, 22), 24: (74, 26), 26: (72, 28),
           32: (72, 34), 34: (74, 36), 36: (76, 38), 40: (79, 42), 42: (77, 44),
           48: (76, 50), 50: (74, 52), 52: (72, 54), 58: (72, 62)}
CHORDS = ["C"] * 16 + ["F"] * 8 + ["G"] * 8 + ["C"] * 16 + ["G"] * 8 + ["C"] * 8


def test_defaults_are_the_recommended_set():
    from uketabpro.config import Settings, extras_from

    x = ArrangeExtras()
    on = {n for n, *_ in EXTRAS if getattr(x, n)}
    assert on == {"ending", "swing_feel", "fills", "campanella", "bass_line", "expression",
                  "hand_planning", "free_hand", "easy_position", "low_bass", "split_repeats"}
    assert x.difficulty == "medium" and x.level == 1
    s = Settings()
    assert s.instrument == "ukulele" and extras_from(s) == x          # high G by default


def test_command_line_switches():
    from uketabpro.cli import build_parser

    a = build_parser().parse_args(["tab", "x.mp3", "--difficulty", "easy", "--no-fills", "--vary-repeats"])
    assert a.difficulty == "easy" and a.no_fills and a.vary_repeats and not a.no_ending


def test_ending_follows_the_difficulty():
    prev = [Bar(index=0, start=0.0, end=2.0, events=[], chords=[(0, "C")])]
    easy = AR.ending_bar(prev, ("C", "major"), UKE, "fingerstyle", 0, 16)
    assert len(easy.events) == 1 and easy.events[0].strum == "down" and not easy.events[0].roll
    med = AR.ending_bar(prev, ("C", "major"), UKE, "fingerstyle", 1, 16)
    assert med.events[0].roll and med.chords == [(0, "C")] and med.start == 2.0
    adv = AR.ending_bar(prev, ("C", "major"), UKE, "fingerstyle", 2, 16)
    assert all(n.harmonic and n.fret == 12 for n in adv.events[1].notes)      # gCEA harmonics = C6
    adv_f = AR.ending_bar(prev, ("F", "major"), UKE, "fingerstyle", 2, 16)
    assert adv_f.events[1].tremolo and not any(n.harmonic for n in adv_f.events[1].notes)
    adv_am = AR.ending_bar(prev, ("A", "minor"), UKE, "fingerstyle", 2, 16)
    assert any(n.harmonic for n in adv_am.events[1].notes)                   # Am7
    mel = AR.ending_bar(prev, ("G", "major"), UKE, "melody", 1, 16)
    assert len(mel.events) == 1 and len(mel.events[0].notes) == 1 and mel.events[0].notes[0].pitch % 12 == 7


def test_swing_patterns():
    assert choose_pattern(4, 150, swing=True) == "shuffle" and choose_pattern(3, 90, swing=True) == "shuffle3"
    melody = {0: (72, 8), 8: (74, 16)}
    on = arrange_fingerstyle(melody, ["C"] * 16, 4, 150, UKE, ["strum", "strum"], swing=True,
                             extras=_ex(swing_feel=True))
    off = arrange_fingerstyle(melody, ["C"] * 16, 4, 150, UKE, ["strum", "strum"], swing=True, extras=_ex())
    ups = lambda evs: sum(1 for g, e in evs.items() if g % 2 and e.strum == "up")
    assert ups(on) >= 7 and ups(on) > ups(off)
    # picked bars: something on every off-beat, so the long-short feel is heard
    picked = arrange_fingerstyle(melody, ["C"] * 16, 4, 150, UKE, swing=True, extras=_ex(swing_feel=True))
    assert sum(1 for g in picked if g % 2) >= 6


def test_fills_between_phrases():
    plain = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, UKE, extras=_ex())
    texts = {}
    filled = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, UKE, key=("C", "major"),
                                 extras=_ex(fills=True, campanella=True), bar_text=texts)
    changed = [g for g in filled if g not in plain or [n.pitch for n in filled[g].notes] !=
               [n.pitch for n in plain[g].notes]]
    assert changed
    for g in changed:                                # fills sit where the tune rests
        assert not any(a < g < b for a, (_, b) in PHRASES.items() if a != g) or g not in PHRASES
    for g, e in filled.items():                      # still one note per string and playable
        assert len({n.string for n in e.notes}) == len(e.notes)
        assert all(UKE.lowest <= n.pitch <= UKE.highest for n in e.notes)
    rolls = [e for e in filled.values() if e.roll]
    runs = [g for g in changed if len(filled[g].notes) == 1]
    assert rolls or runs
    easy = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, UKE, key=("C", "major"),
                               extras=_ex(fills=True, difficulty="easy"))
    assert all(len(easy[g].notes) > 1 for g in easy if g not in plain)   # easy: rolled chords, no runs


def test_campanella_fingering_rings_across_strings():
    run = [67, 69, 71, 72, 74]                       # G A B C D
    camp = _finger_line(run, (67, 60, 64, 69), None, True, span=3)
    assert camp and all(a[0] != b[0] for a, b in zip(camp, camp[1:]))
    normal = _finger_line(run, (67, 60, 64, 69), None, False, span=4)
    assert normal and sum(a[0] == b[0] for a, b in zip(normal, normal[1:])) >= 1
    for (s, f), p in zip(camp, run):
        assert (67, 60, 64, 69)[s] + f == p


def test_low_g_bass_line():
    bass = [7 if (g // 8) % 2 else 0 for g in range(64)]        # G and C from the "recording"
    ev = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, LOWG, bass_at=bass, extras=_ex(bass_line=True))
    for g in (0, 4, 8, 12):
        assert min(n.pitch for n in ev[g].notes) % 12 == bass[g]          # the bass is the lowest note
    assert any(n.string == 0 and n.pitch == 55 for g in (8, 12) for n in ev[g].notes)   # G on the low string
    # high G tuning: the switch does nothing (there is no low string)
    hi = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, UKE, bass_at=bass, extras=_ex(bass_line=True))
    ref = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, UKE, extras=_ex())
    assert {g: [n.pitch for n in e.notes] for g, e in hi.items()} == {g: [n.pitch for n in e.notes]
                                                                      for g, e in ref.items()}


def test_expression_and_difficulty():
    texts = {}
    ev = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, UKE, extras=_ex(expression=True), bar_text=texts)
    assert any(e.accent for e in ev.values()) and texts.get(0) == "let ring"
    none = arrange_fingerstyle(PHRASES, CHORDS, 4, 90, UKE, extras=_ex())
    assert not any(e.accent for e in none.values())
    # quick steps on one string: more hammer-ons / pull-offs at higher difficulty
    tune = {g: (72 + (2 if g % 2 else 0), g + 1) for g in range(0, 64)}
    count = lambda lvl: sum(1 for e in arrange_fingerstyle(tune, ["C"] * 64, 4, 90, UKE,
                                                           extras=_ex(difficulty=lvl)).values() if e.tech)
    assert count("easy") < count("medium") <= count("advanced")


def test_repeated_parts_are_varied():
    mel = {g: (72, g + 1) for g in range(0, 32, 8)}                     # one tune note per bar
    var = AR.repeat_variation(mel, ["C"] * 8 + ["F"] * 8 + ["C"] * 8 + ["C"] * 8, 8)
    assert var == [0, 0, 1, 2]
    a = arrange_fingerstyle(mel, ["C"] * 32, 4, 90, UKE, extras=_ex(vary_repeats=True), variation=[0, 1, 2, 0])
    sig = lambda b: [tuple(n.pitch for n in a[g].notes) if g in a else () for g in range(8 * b, 8 * b + 8)]
    assert sig(0) == sig(3) and sig(1) != sig(0)
    assert any(a[g].strum for g in range(16, 24) if g in a)               # 3rd time: strummed (fuller)


def test_richer_chords_only_where_the_recording_has_them():
    frames = 400
    grid = [(i * 2.0, i * 2.0 + np.arange(16) * 0.125) for i in range(2)]
    ch = np.zeros((12, frames)) + 0.05
    hop_t = 512 / 22050
    for f in range(frames):
        t = f * hop_t
        ch[0, f] = ch[7, f] = 1.0                    # C and G throughout
        if t < 1.0:
            ch[5, f] = 0.9                           # bar 1, first half: F (the 4th) instead of E
        elif t < 2.0:
            ch[4, f] = 0.9
        else:
            ch[4, f] = 0.9                           # bar 2: plain C major
    chords = [[(0, "C")], [(0, "C")]]
    assert AR.enrich_chords(chords, grid, ch, 16) == 1
    assert chords[0] == [(0, "Csus4"), (8, "C")] and chords[1] == [(0, "C")]


def test_instrumental_line_needs_a_clear_moving_top_line():
    from uketabpro.analysis import RawNote

    grid = [(b * 2.0, b * 2.0 + np.arange(16) * 0.125) for b in range(4)]
    riff = [RawNote(b * 2.0 + k * 0.5, b * 2.0 + k * 0.5 + 0.4, 72 + (k * 2) % 7, 0.8)
            for b in range(2) for k in range(4)]
    pad = [RawNote(b * 2.0 + k * 0.5, b * 2.0 + k * 0.5 + 0.4, 60, 0.3) for b in range(2) for k in range(4)]
    sung = [RawNote(4.0 + k * 0.5, 4.4 + k * 0.5, 67, 0.7) for k in range(8)]
    line = AR.instrumental_line(riff + pad, sung, grid)
    assert len(line) == 8 and all(n.pitch >= 72 for n in line)
    held = [RawNote(b * 2.0 + k * 0.5, b * 2.0 + k * 0.5 + 0.4, 72, 0.8) for b in range(2) for k in range(4)]
    assert AR.instrumental_line(held, sung, grid) == []                    # one held note is not a riff


def test_new_marks_are_written(tmp_path):
    from uketabpro.render.lilypond import to_lilypond
    from uketabpro.render.musicxml import to_musicxml
    from uketabpro.render.text import to_text

    chord = [Note(pitch=p, string=s, fret=0) for s, p in enumerate((67, 60, 64, 69))]
    harm = [Note(pitch=p + 12, string=s, fret=12, harmonic=True) for s, p in enumerate((67, 60, 64, 69))]
    bars = [Bar(index=0, start=0, end=2, events=[Event(slot=0, notes=chord, roll=True),
                                                 Event(slot=8, notes=harm)], chords=[(0, "C")], text="let ring"),
            Bar(index=1, start=2, end=4, events=[Event(slot=0, notes=chord[:1])], chords=[(0, "Cadd9")])]
    sc = Score(title="t", instrument_key="ukulele", tempo=90, beats_per_bar=4, key="C major", bars=bars,
               arrangement="fingerstyle")
    ly, xml, txt = to_lilypond(sc), to_musicxml(sc), to_text(sc)
    assert "\\arpeggio" in ly and "\\harmonic" in ly and '"let ring"' in ly and ":5.9" in ly
    assert "<arpeggiate/>" in xml and "<natural/>" in xml and "let ring" in xml and "<degree-type>add" in xml
    assert "12*" in txt and "let ring" in txt
    back = Score.from_dict(sc.to_dict())
    assert back.bars[0].events[0].roll and back.bars[0].events[1].notes[0].harmonic and back.bars[0].text


@pytest.mark.parametrize("difficulty", ["easy", "advanced"])
def test_whole_arrangement_with_extras(difficulty):
    from .test_arrange import EB_CHORDS, EB_TUNE, band_song

    y, _ = band_song(EB_CHORDS, EB_TUNE)
    for inst in (UKE, LOWG):
        x = ArrangeExtras(difficulty=difficulty, vary_repeats=True, intro_riff=True, rich_chords=True)
        bars, info = AR.arrange(y, inst, style="fingerstyle", log=lambda m: None, extras=x)
        assert bars[-1].chords[0][1] == "Eb" and bars[-1].events                # ending on the home chord (key kept)
        for b in bars:
            for e in b.events:
                assert all(inst.lowest <= n.pitch <= inst.highest for n in e.notes)
                assert all(n.pitch == inst.strings[n.string][1] + n.fret for n in e.notes)
                fretted = [n.fret for n in e.notes if n.fret and not n.harmonic]
                assert not fretted or max(fretted) - min(fretted) <= 4
