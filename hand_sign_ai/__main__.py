"""Module entrypoint for `python -m hand_sign_ai`."""

from __future__ import annotations

import sys

from hand_sign_ai.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
