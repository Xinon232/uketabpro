"""User settings and API key storage.

The API key is kept in the operating system's credential store (Windows Credential Manager, or the
Secret Service / KWallet on Linux) through `keyring`. If no credential store is available, it falls back
to the settings file in the user's config folder, readable only by the user where the OS supports that.
The ANTHROPIC_API_KEY environment variable is used when nothing is saved.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional, Tuple

from platformdirs import user_config_dir

KEYRING_SERVICE = "uketabpro"
KEYRING_USER = "anthropic_api_key"
DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class Settings:
    use_llm: bool = False
    model: str = DEFAULT_MODEL
    effort: str = "high"
    instrument: str = "ukulele"
    beats_per_bar: int = 0      # 0 = detect
    sensitivity: float = 0.5
    find_repeats: bool = True
    output_dir: str = ""
    lilypond_path: str = ""
    api_key_in_file: str = ""   # only used when no OS credential store is available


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
                if k in known:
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


def _keyring():
    try:
        import keyring
        from keyring.backends import fail

        kr = keyring.get_keyring()
        if isinstance(kr, fail.Keyring):
            return None
        return keyring
    except Exception:
        return None


def save_api_key(key: str) -> str:
    """Store the key. Returns a short description of where it went."""
    key = key.strip()
    kr = _keyring()
    s = load_settings()
    if kr is not None:
        try:
            if key:
                kr.set_password(KEYRING_SERVICE, KEYRING_USER, key)
            else:
                try:
                    kr.delete_password(KEYRING_SERVICE, KEYRING_USER)
                except Exception:
                    pass
            if s.api_key_in_file:
                s.api_key_in_file = ""
                save_settings(s)
            return "system credential store"
        except Exception:
            pass
    s.api_key_in_file = key
    path = save_settings(s)
    return f"settings file ({path})"


def get_api_key() -> Tuple[Optional[str], str]:
    """Return (key or None, source description)."""
    kr = _keyring()
    if kr is not None:
        try:
            k = kr.get_password(KEYRING_SERVICE, KEYRING_USER)
            if k:
                return k, "system credential store"
        except Exception:
            pass
    s = load_settings()
    if s.api_key_in_file:
        return s.api_key_in_file, "settings file"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"], "ANTHROPIC_API_KEY environment variable"
    return None, "not set"


def mask(key: Optional[str]) -> str:
    if not key:
        return "(none)"
    return key[:7] + "..." + key[-4:] if len(key) > 12 else "***"
