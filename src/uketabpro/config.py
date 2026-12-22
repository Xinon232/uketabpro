"""User settings, stored as JSON in the user's config folder."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from platformdirs import user_config_dir


@dataclass
class Settings:
    instrument: str = "ukulele"
    beats_per_bar: int = 0          # 0 = detect 3/4 or 4/4
    sensitivity: float = 0.5
    # automatic clean-up and structure features (each can be switched off in the window)
    find_repeats: bool = True       # write repeated passages once with repeat signs
    label_sections: bool = False    # mark sections (Intro, A, B, ...) - experimental, off by default
    repeat_voting: bool = True      # fix notes by comparing passages that are played several times
    clean_titles: bool = True       # tidy video titles ("... (Ukulele Cover)" -> song name)
    percussive: bool = True         # write chucks (muted strums, X) and knocks (taps on the body)
    legato: bool = True             # write hammer-ons and pull-offs (notes not picked again)
    arrange_style: str = "fingerstyle"  # style for "Any music" (the mode itself always starts at "Ukulele recording")
    # "Any music" extras (see model.EXTRAS); the defaults are the recommended set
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
    show_hidden: bool = False       # hidden files and folders in the Browse / Choose windows
    last_dir: str = ""              # where the last recording was picked
    output_dir: str = ""
    lilypond_path: str = ""


def extras_from(s: "Settings"):
    from .model import EXTRAS, ArrangeExtras

    return ArrangeExtras(difficulty=s.difficulty, **{f: bool(getattr(s, f)) for f, *_ in EXTRAS})


def config_path() -> Path:
    return Path(user_config_dir("uketabpro", appauthor=False)) / "settings.json"


def load_settings() -> Settings:
    p = config_path()
    s = Settings()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            known = {f.name for f in fields(Settings)}
            for k, v in data.items():
                if k in known:  # settings from older versions (e.g. the removed AI review) are ignored
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass
    return s


def save_settings(s: Settings) -> Path:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")
    try:
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return p
