"""Convenience entrypoint for real-time webcam hand-sign inference."""

from __future__ import annotations

import sys

from hand_sign_ai.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))
