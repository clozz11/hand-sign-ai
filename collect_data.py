"""Convenience entrypoint for webcam gesture data collection."""

from __future__ import annotations

import sys

from hand_sign_ai.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["collect", *sys.argv[1:]]))
