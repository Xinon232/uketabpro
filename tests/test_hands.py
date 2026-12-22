"""Playable hand positions in arrangements (each a switch, on by default): phrase-wise planning, freeing the
hand at leaps, Easy in first position, the low-G bass kept low, and sung repeated notes split."""

import numpy as np

from uketabpro import arrange as AR
from uketabpro.fingerstyle import _free_hand, arrange_fingerstyle, plan_positions
from uketabpro.model import EXTRAS, INSTRUMENTS, ArrangeExtras, Event, Note

UKE = INSTRUMENTS["ukulele"]
LOWG = INSTRUMENTS["ukulele-lowg"]
STR = tuple(p for _, p in UKE.strings)


def _ex(**kw):
    base = {name: False for name, *_ in EXTRAS}
    base.update(kw)
    return ArrangeExtras(**base)


def _jumps(voicings, keys):
    """Hand moves of 5+ frets between consecutive tune notes."""
    pos = [min((f for _, f, _ in voicings[k] if f > 0), default=None) for k in keys]
    pos = [p for p in pos if p is not None]
    return sum(abs(a - b) >= 5 for a, b in zip(pos, pos[1:]))


def test_planning_keeps_the_hand_up_the_neck():
    # F5 only exists at fret 8 (A string) on a high-G ukulele; the notes around it should stay up there
    # (Bb4 on E6, C5 on E8) instead of bouncing to first position and back
    tune = {0: (77, 1), 1: (70, 2), 2: (72, 3), 3: (70, 4), 4: (77, 6)}
    plan = plan_positions(tune, ["Bb"] * 8, STR, 110, level=2)
    assert set(plan) == set(tune)
    assert all(plan[k][-1][2] == tune[k][0] for k in tune)          # the tune note is on top of each shape
    assert _jumps(plan, sorted(tune)) == 0


def test_easy_planning_stays_in_first_position():
    tune = {0: (64, 2), 2: (65, 4), 4: (67, 6), 6: (69, 8)}
    plan = plan_positions(tune, ["C"] * 8 + ["F"] * 8, STR, 90, level=0)
    assert max(f for v in plan.values() for _, f, _ in v) <= 4


def test_free_hand_drops_chord_notes_next_to_a_leap():
    out = {0: Event(slot=0, notes=[Note(61, 1, 1), Note(65, 2, 1), Note(73, 3, 4, amp=0.9)]),
           1: Event(slot=2, notes=[Note(77, 3, 8, amp=0.9)])}
    _free_hand(out, 8, 110)
    assert [n.pitch for n in out[0].notes] == [73]                   # only the tune note is left
    calm = {0: Event(slot=0, notes=[Note(61, 1, 1), Note(73, 3, 4, amp=0.9)]),
            4: Event(slot=8, notes=[Note(77, 3, 8, amp=0.9)])}       # a half note later: time enough
    _free_hand(calm, 8, 110)
    assert len(calm[0].notes) == 2


def test_switches_change_the_arrangement():
    tune = {0: (77, 1), 1: (70, 2), 2: (72, 3), 3: (70, 4), 4: (77, 6), 8: (72, 10), 10: (74, 12)}
    chords = ["Bb"] * 8 + ["C"] * 8
    on = arrange_fingerstyle(tune, chords, 4, 110, UKE, extras=_ex(hand_planning=True, free_hand=True))
    off = arrange_fingerstyle(tune, chords, 4, 110, UKE, extras=_ex())
    for ev in (on, off):                                             # the tune is the same either way
        assert all(max(n.pitch for n in ev[k].notes) == tune[k][0] for k in tune)
    assert {k: [(n.string, n.fret) for n in e.notes] for k, e in on.items()} != \
        {k: [(n.string, n.fret) for n in e.notes] for k, e in off.items()}


def test_low_bass_stays_on_the_low_frets():
    tune = {0: (72, 2), 2: (74, 4), 4: (76, 6), 8: (74, 10), 10: (72, 12), 16: (76, 18), 18: (74, 20)}
    chords = ["C"] * 8 + ["D"] * 8 + ["C"] * 8
    bass = [0] * 8 + [2] * 8 + [0] * 8                                # C, D, C from the recording
    beats = (0, 4, 8, 12, 16)
    ev = arrange_fingerstyle(tune, chords, 4, 90, LOWG, bass_at=bass, extras=_ex(bass_line=True, low_bass=True))
    for g in beats:
        assert all(n.fret <= 4 for n in ev[g].notes if n.string == 0)
        assert min(n.pitch for n in ev[g].notes) % 12 == bass[g]    # C and D are played on the C string
    assert any(n.string == 1 and n.fret == 2 for n in ev[12].notes)
    wide = arrange_fingerstyle(tune, chords, 4, 90, LOWG, bass_at=bass, extras=_ex(bass_line=True))
    assert any(n.string == 0 and n.fret >= 5 for g in beats for n in wide[g].notes)


def _joined_repeat(dip: float):
    """Activation matrices: one pitch sung twice; between the notes the sound only drops to `dip`."""
    fps, n = 100.0, 120
    note = np.zeros((n, 88)); onset = np.zeros((n, 88)); p = 71 - 21
    note[10:110, p] = 0.85
    note[56:60, p] = dip
    onset[10:13, p] = [0.6, 0.9, 0.5]
    onset[60:63, p] = [0.6, 0.9, 0.5]
    return {"note": note, "onset": onset}, fps


def test_sung_repeated_notes_are_split():
    act, fps = _joined_repeat(0.72)                                  # hardly any dip, but a sharp new attack
    one = AR.extract_melody(act, fps, split_joined=False, min_margin=0)
    two = AR.extract_melody(act, fps, split_joined=True, min_margin=0)
    assert len(one) == 1 and len(two) == 2 and all(x.pitch == 71 for x in two)
    held, _ = _joined_repeat(0.85)                                    # no dip at all: a held note, not split
    held["onset"][60:63] = 0.0
    assert len(AR.extract_melody(held, fps, split_joined=True, min_margin=0)) == 1


def test_defaults_and_command_line():
    from uketabpro.cli import build_parser

    x = ArrangeExtras()
    assert x.hand_planning and x.free_hand and x.easy_position and x.low_bass and x.split_repeats
    a = build_parser().parse_args(["tab", "x.mp3", "--no-hand-planning", "--no-free-hand", "--no-easy-position",
                                   "--no-low-bass", "--no-split-repeats"])
    assert a.no_hand_planning and a.no_free_hand and a.no_easy_position and a.no_low_bass and a.no_split_repeats


def test_single_notes_have_no_strum_or_roll_mark():
    tune = {g: (77 if g % 4 == 0 else 68, g + 1) for g in range(0, 32, 2)}
    ev = arrange_fingerstyle(tune, ["Db"] * 32, 4, 110, UKE, textures=["strum"] * 2 + ["pick"] * 2,
                             extras=ArrangeExtras(difficulty="advanced"))
    assert not [g for g, e in ev.items() if len(e.notes) == 1 and not e.perc and (e.strum or e.roll)]
