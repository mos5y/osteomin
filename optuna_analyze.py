from __future__ import annotations

import argparse
from pathlib import Path

from optuna_optimize import build_evaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze and visualize an OsteoMin Optuna study.")
    parser.add_argument("--storage", required=True)
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("optimizer_analysis"))
    parser.add_argument("--local-step", type=float, default=0.1)
    parser.add_argument("--local-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--total-hours", type=int, default=672)
    parser.add_argument("--initial-cells", type=int, default=72)
    parser.add_argument("--evaluation-runs", type=int, default=5)
    parser.add_argument("--objective-metric", default="ha_total")
    parser.add_argument("--material-model", choices=("nichol2010", "baseline", "dataset"), default="nichol2010")
    parser.add_argument("--material-dataset", type=Path)
    parser.add_argument("--material-measurement-state", default="hydrated")
    parser.add_argument("--concentration-low", type=float, default=5.0)
    parser.add_argument("--concentration-high", type=float, default=15.0)
    parser.add_argument("--dom-low", type=float, default=53.8)
    parser.add_argument("--dom-high", type=float, default=81.4)
    parser.add_argument("--exposure-low", type=float, default=60.0)
    parser.add_argument("--exposure-high", type=float, default=60.0)
    parser.add_argument("--light-intensity-low", type=float, default=6.9)
    parser.add_argument("--light-intensity-high", type=float, default=6.9)
    parser.add_argument("--wavelength-low", type=float, default=365.0)
    parser.add_argument("--wavelength-high", type=float, default=365.0)
    parser.add_argument("--photoinitiator-low", type=float, default=0.5)
    parser.add_argument("--photoinitiator-high", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.local_step <= 0.0 or args.local_step >= 1.0:
        raise SystemExit("--local-step must be between 0 and 1")
    if args.local_runs <= 0:
        raise SystemExit("--local-runs must be positive")
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("Optuna is required to analyze a study") from exc
    from src.optuna_analysis import analyze_study

    study = optuna.load_study(study_name=args.study_name, storage=args.storage)
    evaluator = build_evaluator(args)
    summary = analyze_study(
        study,
        args.output_root,
        evaluator=evaluator,
        local_step=args.local_step,
        local_seeds=tuple(args.seed + 2000 + offset for offset in range(args.local_runs)),
    )
    print(summary)


if __name__ == "__main__":
    main()
