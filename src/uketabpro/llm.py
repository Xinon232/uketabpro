"""Optional LLM pass (Claude): clean up the automatic transcription and add song structure.

The model sees the quantized notes and chords (not the audio) and proposes:
  * corrected bars (spurious notes removed, missing chord tones restored, chord names fixed),
  * section names (Intro, Verse, Chorus, ...),
  * repeats for passages that are played the same way several times,
  * a tidy title.
Every proposed bar is checked against the recording: a change is kept only if the bar still matches the
audio at least as well as before. The program works the same without this step.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional

import numpy as np

from .analysis import CHORD_TYPES, ROOTS
from .model import Bar, Event, Note, Repeat, Score, Section, midi_name, name_to_midi
from .structure import bar_audio_match, bar_similarity

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

CHORD_RE = re.compile(r"^(%s)(%s)$" % ("|".join(sorted(ROOTS, key=len, reverse=True)),
                                       "|".join(sorted(CHORD_TYPES, key=len, reverse=True))))
PITCH_RE = re.compile(r"^[A-G](#|b)?-?\d$")


class LLMError(RuntimeError):
    pass


SYSTEM_PROMPT = """You are an expert ukulele arranger reviewing an automatic transcription of a solo ukulele recording.
An audio model detected the notes and a beat tracker placed them on a 16th-note grid. Typical errors:
- octave overtones: an extra note exactly 12 semitones above a real note,
- ghost notes from string noise or sympathetic ringing (quiet, isolated, out of key),
- missing notes inside strummed chords,
- wrong or jittery chord names,
- tremolo passages (one melody note picked very fast) split into many repeated notes.

Your job is to return corrections that make the tab accurate and readable. Rules:
- Change a bar only when the data shows a clear error. Keep the player's melody, bass line and rhythm.
- Slots are 16th positions inside the bar, 0 to SLOTS-1. Keep events on their slots unless one is clearly a misplaced duplicate.
- At most 4 notes may sound at once (4 strings). Every pitch must be within the instrument range given.
- Pitch names use the format C4, F#4, Bb4 (scientific pitch, middle C = C4).
- Chord labels use a root from {C, C#, D, Eb, E, F, F#, G, Ab, A, Bb, B} plus one of "", m, 7, m7, maj7, sus4 (e.g. Dm, Bb, A7).
- For changed bars, return the complete corrected bar: all events and chord labels. Leave unchanged bars out.
- Sections: name the parts of the song (Intro, Verse, Chorus, Bridge, Solo, Outro, ...) with bar ranges that cover the piece, and an optional short playing hint (for example "let ring" or "strum, accent 2 and 4").
- Repeats: only for consecutive copies of a block that are (after your corrections) essentially identical. start_bar is the first bar of the first copy, length is the block size in bars, times is the total number of plays.
- Title: a clean "Song (Artist)" style title if the source title makes it clear, else keep it.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "bar_edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "chords": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"slot": {"type": "integer"}, "label": {"type": "string"}},
                            "required": ["slot", "label"],
                            "additionalProperties": False,
                        },
                    },
                    "events": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "slot": {"type": "integer"},
                                "pitches": {"type": "array", "items": {"type": "string"}},
                                "tremolo": {"type": "boolean"},
                            },
                            "required": ["slot", "pitches", "tremolo"],
                            "additionalProperties": False,
                        },
                    },
                    "reason": {"type": "string"},
                },
                "required": ["index", "chords", "events", "reason"],
                "additionalProperties": False,
            },
        },
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "start_bar": {"type": "integer"},
                    "end_bar": {"type": "integer"},
                    "note": {"type": "string"},
                },
                "required": ["name", "start_bar", "end_bar", "note"],
                "additionalProperties": False,
            },
        },
        "repeats": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_bar": {"type": "integer"},
                    "length": {"type": "integer"},
                    "times": {"type": "integer"},
                },
                "required": ["start_bar", "length", "times"],
                "additionalProperties": False,
            },
        },
        "remarks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "bar_edits", "sections", "repeats", "remarks"],
    "additionalProperties": False,
}


def _score_payload(score: Score) -> dict:
    inst = score.instrument
    return {
        "source_title": score.title,
        "instrument": inst.name,
        "range": [midi_name(inst.lowest), midi_name(inst.highest)],
        "key_estimate": score.key,
        "tempo_bpm": round(score.tempo),
        "time_signature": f"{score.beats_per_bar}/4",
        "SLOTS": score.slots_per_bar,
        "bars": [
            {
                "index": b.index,
                "chords": [[s, lab] for s, lab in b.chords],
                "events": [[e.slot, [midi_name(p) for p in e.pitches()]] + (["trem"] if e.tremolo else [])
                           for e in sorted(b.events, key=lambda e: e.slot)],
            }
            for b in score.bars
        ],
    }


def call_claude(score: Score, api_key: Optional[str], model: str, effort: str,
                log: Callable[[str], None] = print) -> dict:
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise LLMError("The 'anthropic' package is not installed: pip install anthropic") from exc

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    payload = json.dumps(_score_payload(score), separators=(",", ":"))
    user = ("Here is the transcription as JSON. Each event is [slot, [pitches]] with an optional 'trem' flag.\n\n"
            + payload)
    kwargs = dict(
        model=model,
        max_tokens=64000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    log(f"Asking {model} to review {len(score.bars)} bars ...")
    try:
        if model in FALLBACK_MODELS:
            with client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **kwargs) as stream:
                msg = stream.get_final_message()
        else:
            with client.messages.stream(**kwargs) as stream:
                msg = stream.get_final_message()
    except anthropic.AuthenticationError as exc:
        raise LLMError("The API key was rejected. Check it in Settings.") from exc
    except anthropic.PermissionDeniedError as exc:
        raise LLMError(f"The API key has no access to {model}.") from exc
    except anthropic.NotFoundError as exc:
        raise LLMError(f"Unknown model '{model}'.") from exc
    except anthropic.RateLimitError as exc:
        raise LLMError("Rate limited by the API. Try again in a minute.") from exc
    except anthropic.APIStatusError as exc:
        raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise LLMError("Could not reach the Anthropic API (network problem).") from exc

    if msg.stop_reason == "refusal":
        raise LLMError("The model declined this request.")
    if msg.stop_reason == "max_tokens":
        raise LLMError("The model's answer was cut off (song too long for one request).")
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except ValueError as exc:
        raise LLMError("The model returned invalid JSON.") from exc


def apply_suggestions(score: Score, data: dict, chroma: np.ndarray, log: Callable[[str], None] = print,
                      tolerance: float = 0.03) -> Dict[str, int]:
    """Apply validated suggestions in place. Returns counters for the log."""
    inst = score.instrument
    slots = score.slots_per_bar
    stats = {"accepted": 0, "rejected": 0, "sections": 0, "repeats": 0}
    by_index = {b.index: k for k, b in enumerate(score.bars)}

    for edit in data.get("bar_edits", []):
        k = by_index.get(edit.get("index"))
        if k is None:
            continue
        old = score.bars[k]
        events: List[Event] = []
        ok = True
        old_by_slot = {e.slot: e for e in old.events}
        for ev in edit.get("events", []):
            slot = ev.get("slot")
            if not isinstance(slot, int) or not 0 <= slot < slots:
                ok = False
                break
            pitches = []
            for name in ev.get("pitches", []):
                if not PITCH_RE.match(name):
                    ok = False
                    break
                p = name_to_midi(name)
                if not inst.lowest <= p <= inst.highest:
                    ok = False
                    break
                if p not in pitches:
                    pitches.append(p)
            if not ok or not pitches or len(pitches) > len(inst.strings):
                ok = False
                break
            prev = old_by_slot.get(slot)
            events.append(Event(slot=slot, notes=[Note(pitch=p) for p in pitches], tremolo=bool(ev.get("tremolo")),
                                strum=prev.strum if prev else None, accent=prev.accent if prev else False))
        chords = [(c["slot"], c["label"]) for c in edit.get("chords", [])
                  if isinstance(c.get("slot"), int) and 0 <= c["slot"] < slots and CHORD_RE.match(c.get("label", ""))]
        if not ok:
            stats["rejected"] += 1
            continue
        events.sort(key=lambda e: e.slot)
        new = Bar(index=old.index, start=old.start, end=old.end, events=events, chords=sorted(chords))
        before = bar_audio_match(old, chroma, slots)
        after = bar_audio_match(new, chroma, slots)
        if after + tolerance >= before:
            score.bars[k] = new
            stats["accepted"] += 1
        else:
            stats["rejected"] += 1

    n = len(score.bars)
    secs = []
    for s in data.get("sections", []):
        a, z = s.get("start_bar"), s.get("end_bar")
        if isinstance(z, int):
            z = min(z, n - 1)
        if isinstance(a, int) and isinstance(z, int) and 0 <= a <= z and s.get("name"):
            secs.append(Section(name=s["name"][:30], start_bar=a, end_bar=z, note=(s.get("note") or "")[:80]))
    secs.sort(key=lambda s: s.start_bar)
    if secs:
        score.sections = secs
        stats["sections"] = len(secs)

    reps = []
    taken = set()
    for r in data.get("repeats", []):
        a, L, t = r.get("start_bar"), r.get("length"), r.get("times")
        if not all(isinstance(x, int) for x in (a, L, t)) or L < 1 or t < 2 or a < 0 or a + L * t > n:
            continue
        cover = set(range(a, a + L * t))
        if cover & taken:
            continue
        sims = [bar_similarity(score.bars[a + i], score.bars[a + c * L + i]) for c in range(1, t) for i in range(L)]
        if sims and min(sims) >= 0.6:
            reps.append(Repeat(start_bar=a, length=L, times=t))
            taken |= cover
    score.repeats = sorted(reps, key=lambda r: r.start_bar)
    stats["repeats"] = len(reps)

    title = (data.get("title") or "").strip()
    if title and len(title) < 120:
        score.title = title
    score.notes += [r[:160] for r in data.get("remarks", [])[:3]]
    return stats
