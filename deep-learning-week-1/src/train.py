"""Command-line runner for the Week 1 numerical pattern predictor."""
import argparse
import json
from pathlib import Path
from src.pattern_predictor import run_project


def main():
    parser = argparse.ArgumentParser(description="Train the PyTorch numerical pattern predictor.")
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    _, _, _, _, metrics = run_project(args.output_dir, epochs=args.epochs, seed=args.seed)
    print(json.dumps(metrics, indent=2))
    print(f"Charts and metrics saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
