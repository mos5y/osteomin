from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.cell_response import HillStiffnessCellResponseModel
from src.experiment_evaluator import ExperimentEvaluator, GelMASearchSpace
from src.material import GelMAPropertyModel, Nichol2010GelMAPropertyModel
from src.material_dataset import DataBackedGelMAPropertyModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize GelMA conditions with Optuna and OsteoMin."
    )
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--total-hours", type=int, default=672)
    parser.add_argument("--initial-cells", type=int, default=72)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--sampler-seed", type=int, default=12345)
    parser.add_argument("--evaluation-runs", type=int, default=5)
    parser.add_argument("--validation-runs", type=int, default=5)
    parser.add_argument("--objective-metric", default="ha_total")
    parser.add_argument("--output-root", type=Path, default=Path("optimizer_runs"))
    parser.add_argument("--storage", help="Optuna storage URL, for example sqlite:///optuna.db")
    parser.add_argument("--study-name", default="osteomin-gelma")
    parser.add_argument("--load-if-exists", action="store_true")
    parser.add_argument(
        "--material-model",
        choices=("nichol2010", "baseline", "dataset"),
        default="nichol2010",
    )
    parser.add_argument("--material-dataset", type=Path)
    parser.add_argument(
        "--dataset-mode",
        choices=("all", "filtered"),
        default="all",
        help="dataset row selection mode (default: all)",
    )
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


def build_evaluator(args: argparse.Namespace) -> ExperimentEvaluator:
    if args.evaluation_runs <= 0 or args.validation_runs <= 0:
        raise SystemExit("--evaluation-runs and --validation-runs must be positive")
    if args.material_model == "dataset":
        if args.material_dataset is None:
            raise SystemExit("--material-dataset is required with --material-model dataset")
        material_model = DataBackedGelMAPropertyModel.fit_from_csv(
            args.material_dataset,
            measurement_state=args.material_measurement_state,
            dataset_mode=args.dataset_mode,
        )
    elif args.material_model == "baseline":
        material_model = GelMAPropertyModel()
    else:
        material_model = Nichol2010GelMAPropertyModel(strict_domain=False)

    search_space = GelMASearchSpace(
        concentration_wv_percent=(args.concentration_low, args.concentration_high),
        degree_of_methacrylation_percent=(args.dom_low, args.dom_high),
        exposure_time_seconds=(args.exposure_low, args.exposure_high),
        light_intensity_mw_per_cm2=(args.light_intensity_low, args.light_intensity_high),
        wavelength_nm=(args.wavelength_low, args.wavelength_high),
        photoinitiator_concentration_wv_percent=(args.photoinitiator_low, args.photoinitiator_high),
    )
    return ExperimentEvaluator(
        total_hours=args.total_hours,
        initial_cells=args.initial_cells,
        seed=args.seed,
        output_root=args.output_root,
        objective_metric=args.objective_metric,
        material_model=material_model,
        cell_response_model=HillStiffnessCellResponseModel(),
        search_space=search_space,
        evaluation_seeds=tuple(args.seed + offset for offset in range(args.evaluation_runs)),
        validation_seeds=tuple(
            args.seed + 1000 + offset for offset in range(args.validation_runs)
        ),
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit(
            "Optuna is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    if args.n_trials <= 0:
        raise SystemExit("--n-trials must be positive")
    evaluator = build_evaluator(args)
    sampler = optuna.samplers.TPESampler(seed=args.sampler_seed)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=args.load_if_exists,
    )
    study.optimize(evaluator.objective, n_trials=args.n_trials)

    best_condition = evaluator.condition_from_trial(study.best_trial)
    validation = evaluator.validate(
        best_condition,
        trial_number=study.best_trial.number,
    )
    summary = {
        "study_name": study.study_name,
        "best_trial_number": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_trial.params,
        "best_condition": asdict(best_condition),
        "validation": {
            "objective_metric": validation.objective_metric,
            "objective_value": validation.objective_value,
            "mean_metrics": validation.mean_metrics,
            "std_metrics": validation.std_metrics,
            "seeds": list(validation.seeds),
        },
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "optuna_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
