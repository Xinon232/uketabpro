"""Entry point for the PyInstaller build: no arguments opens the window, otherwise the command line."""

import multiprocessing
import sys

from uketabpro.cli import main

def _restore_library_path() -> None:
    """The packaged Linux app points LD_LIBRARY_PATH at its own libraries. Programs it starts (ffmpeg,
    LilyPond, the file opener) must not inherit that, or they fail with GLIBC/library version errors."""
    import os

    if not getattr(sys, "frozen", False) or not sys.platform.startswith("linux"):
        return
    orig = os.environ.get("LD_LIBRARY_PATH_ORIG")
    if orig is not None:
        os.environ["LD_LIBRARY_PATH"] = orig
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _restore_library_path()
    sys.exit(main())
