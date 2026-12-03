"""Command-line interface for Hand Sign AI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from hand_sign_ai.apps import run_collection, run_realtime
from hand_sign_ai.config import InferenceConfig, PathsConfig, TrainingConfig
from hand_sign_ai.dataset import load_dataset
from hand_sign_ai.training import save_metrics, save_model, train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser with collect, train, run, and info subcommands."""
    defaults = PathsConfig()
    train_defaults = TrainingConfig()
    infer_defaults = InferenceConfig()

    parser = argparse.ArgumentParser(
        prog="hand-sign-ai",
        description="Real-time hand sign recognition using MediaPipe and scikit-learn.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # collect
    collect_p = subparsers.add_parser("collect", help="Record labeled hand-sign samples via webcam.")
    collect_p.add_argument("--data", type=Path, default=defaults.data_path, help="Output CSV dataset path.")
    collect_p.add_argument("--camera", type=int, default=infer_defaults.camera_index, help="Webcam device index.")

    # train
    train_p = subparsers.add_parser("train", help="Train and evaluate the Random Forest classifier.")
    train_p.add_argument("--data", type=Path, default=defaults.data_path, help="Input CSV dataset path.")
    train_p.add_argument("--model", type=Path, default=defaults.model_path, help="Output joblib model path.")
    train_p.add_argument("--metrics", type=Path, default=defaults.metrics_path, help="Output JSON metrics path.")
    train_p.add_argument("--estimators", type=int, default=train_defaults.n_estimators, help="Number of trees.")
    train_p.add_argument("--test-size", type=float, default=train_defaults.test_size, help="Test split fraction.")
    train_p.add_argument("--seed", type=int, default=train_defaults.random_state, help="Random seed.")

    # run
    run_p = subparsers.add_parser("run", help="Run real-time hand sign inference via webcam.")
    run_p.add_argument("--model", type=Path, default=defaults.model_path, help="Trained joblib model path.")
    run_p.add_argument("--camera", type=int, default=infer_defaults.camera_index, help="Webcam device index.")
    run_p.add_argument("--window", type=int, default=infer_defaults.smoothing_window, help="Majority-vote window size.")
    run_p.add_argument("--confirm-frames", type=int, default=infer_defaults.confirm_frames, help="Frames needed to commit a letter.")
    run_p.add_argument("--min-confidence", type=float, default=infer_defaults.min_confidence, help="Minimum class probability threshold.")

    # info
    info_p = subparsers.add_parser("info", help="Print dataset summary statistics.")
    info_p.add_argument("--data", type=Path, default=defaults.data_path, help="CSV dataset path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "collect":
        counts = run_collection(data_path=args.data, camera_index=args.camera)
        total = sum(counts.values())
        print(f"Saved {total} new samples to {args.data}.")
        return 0

    if args.command == "train":
        dataset = load_dataset(args.data)
        config = TrainingConfig(
            test_size=args.test_size,
            random_state=args.seed,
            n_estimators=args.estimators,
        )
        result = train_and_evaluate(dataset, config=config)
        saved_model = save_model(result.model, args.model)
        saved_metrics = save_metrics(result, args.metrics)

        print(f"Dataset: {dataset.num_samples} samples across {len(result.labels)} classes")
        print(f"Split: {result.train_samples} train / {result.test_samples} test")
        print(f"Accuracy: {result.accuracy:.4%}\n")
        print(result.report_text)
        print(f"Model saved to: {saved_model}")
        print(f"Metrics saved to: {saved_metrics}")
        return 0

    if args.command == "run":
        config = InferenceConfig(
            camera_index=args.camera,
            smoothing_window=args.window,
            confirm_frames=args.confirm_frames,
            min_confidence=args.min_confidence,
        )
        final_text = run_realtime(model_path=args.model, inference_config=config)
        if final_text:
            print(f"Composed text: {final_text}")
        return 0

    if args.command == "info":
        dataset = load_dataset(args.data)
        counts = dataset.class_counts
        print(f"Dataset path: {args.data}")
        print(f"Total samples: {dataset.num_samples}")
        print(f"Classes ({len(counts)}): {', '.join(f'{k}={v}' for k, v in sorted(counts.items()))}")
        return 0

    parser.print_help()
    return 1
