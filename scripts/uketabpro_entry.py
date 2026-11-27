"""Entry point for the PyInstaller build: no arguments opens the window, otherwise the command line."""

import multiprocessing
import sys

from uketabpro.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
