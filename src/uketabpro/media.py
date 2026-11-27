"""Input handling: local video/audio files and YouTube (or other yt-dlp supported) links."""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SAMPLE_RATE = 22050
URL_RE = re.compile(r"^https?://", re.I)


class MediaError(RuntimeError):
    pass


@dataclass
class LoadedMedia:
    audio: np.ndarray          # mono float32 at SAMPLE_RATE
    title: str
    source: str
    media_path: Path           # local file the audio came from


def ffmpeg_exe() -> str:
    """Path to an ffmpeg binary. Uses the copy bundled with imageio-ffmpeg (Windows + Linux)."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on platform packaging
        import shutil

        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise MediaError("ffmpeg not found. Reinstall uketabpro (it bundles ffmpeg via imageio-ffmpeg) "
                         "or install ffmpeg and put it on PATH.") from exc


def is_url(s: str) -> bool:
    return bool(URL_RE.match(s.strip()))


def download(url: str, workdir: Path, log: Callable[[str], None] = print,
             cookies_from_browser: Optional[str] = None) -> tuple[Path, str]:
    """Download the best audio stream of a YouTube (or other yt-dlp supported) link."""
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise MediaError("yt-dlp is not installed: pip install yt-dlp") from exc

    def hook(d):
        if d.get("status") == "finished":
            log("Download finished, converting...")

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "download.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "ffmpeg_location": ffmpeg_exe(),
    }
    if cookies_from_browser:
        # use the browser's YouTube login cookies (helps with "confirm you're not a bot")
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    log(f"Downloading {url} ...")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:
        msg = str(exc)
        hint = ""
        if "Sign in to confirm" in msg or "bot" in msg.lower():
            hint = ("\nYouTube blocked the download (bot check). This is common on servers and VPNs. "
                    "Try --cookies-from-browser firefox (or chrome/edge) while logged in to YouTube in that "
                    "browser, or download the video in your browser and open the file instead.")
        raise MediaError(f"Could not download {url}: {msg}{hint}") from exc
    files = sorted(workdir.glob("download.*"))
    if not files:
        raise MediaError("Download produced no file.")
    return files[0], info.get("title") or "Untitled"


def decode_audio(path: Path) -> np.ndarray:
    """Decode any audio/video file to mono float32 at SAMPLE_RATE using ffmpeg."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
           "-f", "f32le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.decode(errors="replace")
        if "does not contain any stream" in err or "matches no streams" in err:
            raise MediaError(f"{path.name} has no sound track.") from exc
        if "Invalid data" in err or "moov atom not found" in err or "could not find codec" in err.lower():
            raise MediaError(f"{path.name} is not a video or audio file that can be read (damaged or "
                             "unsupported format).") from exc
        raise MediaError(f"ffmpeg could not read {path.name}: {err.strip()[-300:]}") from exc
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size < 2 * SAMPLE_RATE:
        raise MediaError(f"{path.name} is too short (needs at least 2 seconds of audio).")
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        raise MediaError(f"{path.name} is silent.")
    return audio / peak * 0.9


def load(source: str, workdir: Optional[Path] = None, log: Callable[[str], None] = print,
         start: Optional[float] = None, end: Optional[float] = None,
         cookies_from_browser: Optional[str] = None) -> LoadedMedia:
    source = source.strip().strip('"')
    workdir = Path(workdir or tempfile.mkdtemp(prefix="uketabpro_"))
    workdir.mkdir(parents=True, exist_ok=True)
    if is_url(source):
        path, title = download(source, workdir, log, cookies_from_browser)
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise MediaError(f"File not found: {path}")
        title = path.stem.replace("_", " ")
    log(f"Decoding audio from {path.name} ...")
    audio = decode_audio(path)
    if start or end:
        a = int((start or 0) * SAMPLE_RATE)
        b = int(end * SAMPLE_RATE) if end else len(audio)
        audio = audio[a:b]
    log(f"Audio: {len(audio) / SAMPLE_RATE:.1f} s")
    # for local files only the file name is recorded (it is printed on the sheet)
    shown = source if is_url(source) else path.name
    return LoadedMedia(audio=audio, title=title, source=shown, media_path=path)
