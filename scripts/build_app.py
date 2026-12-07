"""Build a standalone UkeTabPro app with PyInstaller (run it on the OS you are building for).

    pip install pyinstaller
    python scripts/build_app.py

Output: dist/UkeTabPro/ (a folder with the UkeTabPro executable; zip it to share).
On macOS also dist/UkeTabPro.app (double-click to open the window).
LilyPond is not bundled (it is a separate GPL program); the app offers to download it on first use.
"""

import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    entry = ROOT / "scripts" / "uketabpro_entry.py"
    try:  # Deno (installed by yt-dlp[deno]) lets yt-dlp read YouTube pages; bundle it
        import deno

        deno_bin = deno.find_deno_bin()
    except Exception:
        deno_bin = None
    sep = ";" if platform.system() == "Windows" else ":"
    model_dir = ROOT / "src" / "uketabpro" / "vendor" / "basic_pitch"
    assets = ROOT / "src" / "uketabpro" / "assets"
    cmd = [
        sys.executable, "-m", "PyInstaller", str(entry),
        "--name", "UkeTabPro",
        "--noconfirm", "--clean",
        "--paths", str(ROOT / "src"),
        "--add-data", f"{model_dir}{sep}uketabpro/vendor/basic_pitch",
        "--add-data", f"{assets}{sep}uketabpro/assets",
        "--icon", str(assets / ("icon.icns" if platform.system() == "Darwin" else "icon.ico")),
        "--collect-all", "imageio_ffmpeg",
        "--collect-all", "onnxruntime",
        "--collect-data", "librosa",
        "--collect-submodules", "librosa",
        "--collect-submodules", "yt_dlp",
        "--collect-all", "yt_dlp_ejs",
        "--hidden-import", "uketabpro.gui",
    ]
    if deno_bin:
        cmd += ["--add-binary", f"{deno_bin}{sep}deno_bin"]
    else:
        print("WARNING: deno not found - YouTube links may not work in the built app")
    if platform.system() == "Windows":
        # one executable that opens the window when double-clicked and also works from a terminal
        cmd += ["--console"]
    elif platform.system() == "Darwin":
        # an .app bundle: opens the window from Finder; Contents/MacOS/UkeTabPro still takes commands
        cmd += ["--windowed", "--osx-bundle-identifier", "io.github.uketabpro"]
    print(" ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
