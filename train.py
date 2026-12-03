"""Convenience entrypoint for training and evaluating the classifier."""

from __future__ import annotations

import sys

from hand_sign_ai.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
