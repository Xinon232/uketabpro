"""LLM step tests with a fake client (no network, no API key)."""

import json
import types

import numpy as np
import pytest

from uketabpro import llm
from uketabpro.analysis import HOP
from uketabpro.media import SAMPLE_RATE
from uketabpro.model import Bar, Event, Note, Score


def _score():
    bars = []
    for i in range(4):
        evs = [Event(slot=0, notes=[Note(pitch=60), Note(pitch=64), Note(pitch=67)]),
               Event(slot=8, notes=[Note(pitch=72)])]
        bars.append(Bar(index=i, start=i * 2.0, end=(i + 1) * 2.0, events=evs, chords=[(0, "C")]))
    # bar 1 has a spurious F#5 that is not in the audio
    bars[1].events.append(Event(slot=12, notes=[Note(pitch=78)]))
    return Score(title="clip (official) HD", instrument_key="ukulele", tempo=100, beats_per_bar=4,
                 key="C major", bars=bars)


def _chroma_c_major(seconds=8.0):
    frames = int(seconds * SAMPLE_RATE / HOP) + 1
    ch = np.zeros((12, frames))
    ch[[0, 4, 7]] = 1.0
    return ch


def test_apply_accepts_good_edit_rejects_bad_and_validates():
    sc = _score()
    data = {
        "title": "Clip",
        "bar_edits": [
            # good: removes the spurious note
            {"index": 1, "chords": [{"slot": 0, "label": "C"}], "reason": "ghost note",
             "events": [{"slot": 0, "pitches": ["C4", "E4", "G4"], "tremolo": False},
                        {"slot": 8, "pitches": ["C5"], "tremolo": False}]},
            # bad: replaces C major with notes the audio does not contain
            {"index": 2, "chords": [{"slot": 0, "label": "F#"}], "reason": "?",
             "events": [{"slot": 0, "pitches": ["F#4", "A#4", "C#5"], "tremolo": False}]},
            # invalid: slot out of range
            {"index": 3, "chords": [], "reason": "x", "events": [{"slot": 99, "pitches": ["C4"], "tremolo": False}]},
        ],
        "sections": [{"name": "Verse", "start_bar": 0, "end_bar": 3, "note": "let ring"},
                     {"name": "Bogus", "start_bar": 99, "end_bar": 120, "note": ""}],
        "repeats": [{"start_bar": 2, "length": 1, "times": 2}],
        "remarks": [],
    }
    stats = llm.apply_suggestions(sc, data, _chroma_c_major())
    assert stats["accepted"] == 1 and stats["rejected"] == 2
    assert all(p != 78 for e in sc.bars[1].events for p in e.pitches())
    assert sc.bars[2].chords == [(0, "C")]          # bad edit was not applied
    assert [s.name for s in sc.sections] == ["Verse"]
    assert len(sc.repeats) == 1 and sc.title == "Clip"


class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


def _fake_anthropic(monkeypatch, msg, calls):
    import anthropic

    class FakeMessages:
        def stream(self, **kw):
            calls.append(("plain", kw))
            return _FakeStream(msg)

    class FakeBetaMessages:
        def stream(self, **kw):
            calls.append(("beta", kw))
            return _FakeStream(msg)

    class FakeClient:
        def __init__(self, api_key=None, **kw):
            calls.append(("init", api_key))
            self.messages = FakeMessages()
            self.beta = types.SimpleNamespace(messages=FakeBetaMessages())

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)


def _msg(text, stop="end_turn"):
    return types.SimpleNamespace(stop_reason=stop, content=[types.SimpleNamespace(type="text", text=text)])


def test_call_claude_builds_request_and_parses(monkeypatch):
    calls = []
    payload = {"title": "T", "bar_edits": [], "sections": [], "repeats": [], "remarks": []}
    _fake_anthropic(monkeypatch, _msg(json.dumps(payload)), calls)
    out = llm.call_claude(_score(), "sk-test", "claude-opus-5-5", "high", log=lambda m: None)
    assert out == payload
    assert calls[0] == ("init", "sk-test")
    kind, kw = calls[1]
    assert kind == "beta" and kw["fallbacks"] == "default" and kw["betas"] == [llm.FALLBACK_BETA]
    assert kw["output_config"]["format"]["type"] == "json_schema" and kw["output_config"]["effort"] == "high"
    assert kw["model"] == "claude-opus-5-5" and "thinking" not in kw


def test_call_claude_plain_endpoint_for_other_models(monkeypatch):
    calls = []
    payload = {"title": "T", "bar_edits": [], "sections": [], "repeats": [], "remarks": []}
    _fake_anthropic(monkeypatch, _msg(json.dumps(payload)), calls)
    llm.call_claude(_score(), None, "claude-haiku-5-5", "low", log=lambda m: None)
    assert calls[0] == ("init", None) and calls[1][0] == "plain" and "fallbacks" not in calls[1][1]


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_call_claude_errors(monkeypatch, stop):
    _fake_anthropic(monkeypatch, _msg("{}", stop), [])
    with pytest.raises(llm.LLMError):
        llm.call_claude(_score(), "k", "claude-opus-5-5", "high", log=lambda m: None)
