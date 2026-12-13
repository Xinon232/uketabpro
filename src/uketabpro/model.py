"""Data structures shared by the pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def midi_name(p: int) -> str:
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 1}"


def name_to_midi(name: str) -> int:
    """Parse names like 'C4', 'F#3', 'Bb4', 'Eb5'."""
    name = name.strip()
    letter = name[0].upper()
    rest = name[1:]
    acc = 0
    while rest and rest[0] in "#b":
        acc += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[letter]
    return (int(rest) + 1) * 12 + base + acc


@dataclass
class Instrument:
    name: str
    strings: List[Tuple[str, int]]  # (label, open midi pitch), listed from the highest-numbered string (4) to string 1
    max_fret: int = 15

    @property
    def lowest(self) -> int:
        return min(p for _, p in self.strings)

    @property
    def highest(self) -> int:
        return max(p for _, p in self.strings) + self.max_fret

    def string_numbers(self) -> List[int]:
        # tab convention: string 1 is the top tab line (the last entry of self.strings)
        return list(range(len(self.strings), 0, -1))


DIFFICULTIES: Dict[str, str] = {"easy": "Easy", "medium": "Medium", "advanced": "Advanced"}

# extras for "any music" arrangements: (field, label, explanation, default). The defaults are the recommended set.
EXTRAS: List[Tuple[str, str, str, bool]] = [
    ("ending", "Ending", "the last chord is rolled, tremolo-picked or played as harmonics", True),
    ("swing_feel", "Swing patterns", "swung songs get shuffle picking and strumming", True),
    ("fills", "Fills between phrases", "short runs, echoes and rolled chords when the singer rests", True),
    ("campanella", "Campanella runs (high G)", "runs ring across strings like a harp", True),
    ("bass_line", "Bass line (low G)", "the low G string follows the bass of the recording", True),
    ("expression", "Expression marks", "let ring, accents on strong tune notes", True),
    ("vary_repeats", "Vary repeated parts", "repeats are played differently (no repeat signs then)", False),
    ("intro_riff", "Intro riff (experimental)", "parts without singing follow the loudest instrument line", False),
    ("rich_chords", "Richer chords (experimental)", "sus4, add9 and maj7 where the recording has them", False),
    ("hand_planning", "Plan hand positions", "fingerings are chosen for whole phrases, so the hand stays in place", True),
    ("free_hand", "Free the hand at leaps", "next to a big jump up the neck only the tune and open strings sound", True),
    ("easy_position", "Easy: first position", "on Easy, whole phrases are moved to frets 0-5 (the tune keeps its shape)", True),
    ("low_bass", "Low bass only (low G)", "bass notes only on frets 0-4 of the low G string (C, C#, D on the C string)", True),
    ("split_repeats", "Split repeated sung notes", "a note sung twice in a row is written twice, even without a gap", True),
]


@dataclass
class ArrangeExtras:
    difficulty: str = "medium"
    ending: bool = True
    swing_feel: bool = True
    fills: bool = True
    campanella: bool = True
    bass_line: bool = True
    expression: bool = True
    vary_repeats: bool = False
    intro_riff: bool = False
    rich_chords: bool = False
    hand_planning: bool = True
    free_hand: bool = True
    easy_position: bool = True
    low_bass: bool = True
    split_repeats: bool = True

    @property
    def level(self) -> int:
        """0 easy, 1 medium, 2 advanced."""
        return {"easy": 0, "medium": 1, "advanced": 2}.get(self.difficulty, 1)


# arrangement styles for "any music" (see arrange.py)
STYLES: Dict[str, str] = {"fingerstyle": "Fingerstyle", "chordmelody": "Chord-melody (simple)",
                          "melody": "Melody only", "chords": "Chords + strumming"}

INSTRUMENTS: Dict[str, Instrument] = {
    "ukulele": Instrument("Ukulele (G C E A, high G)", [("G", 67), ("C", 60), ("E", 64), ("A", 69)]),
    "ukulele-lowg": Instrument("Ukulele (G C E A, low G)", [("G", 55), ("C", 60), ("E", 64), ("A", 69)]),
    "baritone": Instrument("Baritone ukulele (D G B E)", [("D", 50), ("G", 55), ("B", 59), ("E", 64)]),
}


@dataclass
class Note:
    pitch: int
    string: Optional[int] = None  # index into Instrument.strings
    fret: Optional[int] = None
    amp: float = 0.5
    harmonic: bool = False        # natural harmonic (touch the string over the fret, don't press)


@dataclass
class Event:
    slot: int                     # 16th-note position inside the bar
    notes: List[Note]
    tremolo: bool = False
    strum: Optional[str] = None   # "down" / "up" / None
    accent: bool = False
    rest_after: Optional[int] = None  # slot where a rest starts (sound stops) before the next event
    perc: Optional[str] = None    # "chuck" (muted strum, written X) / "knock" (tap on the body); no notes
    tech: Optional[str] = None    # how the top note is reached from the previous note on the same string:
                                  # "h" hammer-on, "p" pull-off, "sl" slide (not picked again)
    roll: bool = False            # rolled chord: the notes one after the other, low to high, quickly

    def pitches(self) -> List[int]:
        return sorted(n.pitch for n in self.notes)


@dataclass
class Bar:
    index: int
    start: float                  # seconds
    end: float
    events: List[Event] = field(default_factory=list)
    chords: List[Tuple[int, str]] = field(default_factory=list)  # (slot, label)
    text: str = ""                # playing direction printed at the start of the bar (e.g. "let ring")


@dataclass
class Section:
    name: str
    start_bar: int                # index into Score.bars
    end_bar: int                  # inclusive
    note: str = ""


@dataclass
class Repeat:
    start_bar: int
    length: int                   # bars in the repeated block
    times: int                    # total plays


@dataclass
class Score:
    title: str
    instrument_key: str
    tempo: float
    beats_per_bar: int
    key: str                      # e.g. "D minor"
    bars: List[Bar]
    sections: List[Section] = field(default_factory=list)
    repeats: List[Repeat] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)  # remarks printed on the sheet
    source: str = ""
    arrangement: str = ""         # "" = transcription of a ukulele recording, else the arrangement style
    swing: bool = False           # 8th notes are played long-short

    @property
    def slots_per_bar(self) -> int:
        return self.beats_per_bar * 4

    @property
    def instrument(self) -> Instrument:
        return INSTRUMENTS[self.instrument_key]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Score":
        bars = []
        for b in d["bars"]:
            evs = [Event(slot=e["slot"], notes=[Note(**n) for n in e["notes"]], tremolo=e.get("tremolo", False),
                         strum=e.get("strum"), accent=e.get("accent", False), rest_after=e.get("rest_after"),
                         perc=e.get("perc"), tech=e.get("tech"), roll=e.get("roll", False))
                   for e in b["events"]]
            bars.append(Bar(index=b["index"], start=b["start"], end=b["end"], events=evs,
                            chords=[tuple(c) for c in b.get("chords", [])], text=b.get("text", "")))
        return Score(title=d["title"], instrument_key=d["instrument_key"], tempo=d["tempo"],
                     beats_per_bar=d["beats_per_bar"], key=d["key"], bars=bars,
                     sections=[Section(**s) for s in d.get("sections", [])],
                     repeats=[Repeat(**r) for r in d.get("repeats", [])],
                     notes=d.get("notes", []), source=d.get("source", ""),
                     arrangement=d.get("arrangement", ""), swing=d.get("swing", False))
