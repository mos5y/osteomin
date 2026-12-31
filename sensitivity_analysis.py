"""Sensitivity analyses built on the existing ExperimentEvaluator.

This module deliberately does not contain a second simulation implementation.
It selects conditions from an optimizer run, swaps model objects, and delegates
all simulations to :class:`src.experiment_evaluator.ExperimentEvaluator`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.cell_response import HillStiffnessCellResponseModel
from src.config import ABMConfig, FieldConfig
from src.experiment_evaluator import ExperimentEvaluator
from src.material import GelMACondition, MaterialProperties
from src.material_dataset import DataBackedGelMAPropertyModel


EVALUATION_SEEDS = (12345, 12346, 12347, 12348, 12349)
VALIDATION_SEEDS = (13345, 13346, 13347, 13348, 13349)
GRID_CONCENTRATIONS = (5.0, 10.0, 15.0)
GRID_DOM = (53.8, 67.6, 81.4)
CSV_COLUMNS = (
    "case", "concentration_wv_percent", "dom_percent", "effective_modulus_kpa",
    "commitment_rate_multiplier", "ha_total_mean", "ha_total_std",
    "n_osteoblast_mean", "collagen_total_mean", "alp_total_mean", "rank_in_case",
)


CELL_RESPONSE_CASES = {
    "baseline": {"half_max_modulus_kpa": 15.0, "hill_coefficient": 1.0},
    "e50_low": {"half_max_modulus_kpa": 5.0, "hill_coefficient": 1.0},
    "e50_high": {"half_max_modulus_kpa": 35.0, "hill_coefficient": 1.0},
    "n_low": {"half_max_modulus_kpa": 15.0, "hill_coefficient": 0.5},
    "n_high": {"half_max_modulus_kpa": 15.0, "hill_coefficient": 2.0},
}


def _condition_from_dict(value: dict[str, Any]) -> GelMACondition:
    return GelMACondition(
        gelma_concentration_wv_percent=float(value["gelma_concentration_wv_percent"]),
        degree_of_methacrylation_percent=float(value["degree_of_methacrylation_percent"]),
        exposure_time_seconds=float(value.get("exposure_time_seconds", 60.0)),
        light_intensity_mw_per_cm2=float(value.get("light_intensity_mw_per_cm2", 6.9)),
        wavelength_nm=float(value.get("wavelength_nm", 365.0)),
        photoinitiator_concentration_wv_percent=float(
            value.get("photoinitiator_concentration_wv_percent", 0.5)
        ),
    )


def load_trial_conditions(source_runs: str | Path) -> list[dict[str, Any]]:
    """Read every non-validation optimizer aggregate in deterministic order."""
    root = Path(source_runs)
    if not root.exists():
        raise FileNotFoundError(f"source run folder does not exist: {root}")
    items: list[dict[str, Any]] = []
    for path in sorted(root.glob("trial_*/aggregate.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        condition = payload.get("condition")
        if not isinstance(condition, dict):
            continue
        items.append({
            "trial_number": int(path.parent.name.split("_")[-1]),
            "condition": condition,
            "objective_value": float(payload.get("objective_value", "-inf")),
            "source": str(path),
        })
    if not items:
        raise ValueError(f"no trial aggregate.json files found under {root}")
    return items


def select_conditions(source_runs: str | Path, top_n: int = 10) -> list[GelMACondition]:
    """Select the top trials plus the requested 3x3 boundary/interior grid."""
    trials = load_trial_conditions(source_runs)
    selected = [item["condition"] for item in sorted(
        trials, key=lambda item: (-item["objective_value"], item["trial_number"])
    )[:top_n]]
    selected.extend({
        "gelma_concentration_wv_percent": concentration,
        "degree_of_methacrylation_percent": dom,
        "exposure_time_seconds": 60.0,
        "light_intensity_mw_per_cm2": 6.9,
        "wavelength_nm": 365.0,
        "photoinitiator_concentration_wv_percent": 0.5,
    } for concentration in GRID_CONCENTRATIONS for dom in GRID_DOM)
    unique: dict[tuple[float, float, float, float, float, float], GelMACondition] = {}
    for raw in selected:
        condition = _condition_from_dict(raw)
        key = tuple(asdict(condition).values())
        unique[key] = condition
    return list(unique.values())


def hill_model(case: str) -> HillStiffnessCellResponseModel:
    if case not in CELL_RESPONSE_CASES:
        raise KeyError(f"unknown cell-response case: {case}")
    parameters = CELL_RESPONSE_CASES[case]
    return HillStiffnessCellResponseModel(**parameters)


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2:
        return None
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        for rank, index in enumerate(order, 1):
            result[index] = float(rank)
        return result
    ra, rb = ranks(a), ranks(b)
    mean_a, mean_b = sum(ra) / len(ra), sum(rb) / len(rb)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    denominator = math.sqrt(sum((x - mean_a) ** 2 for x in ra) * sum((y - mean_b) ** 2 for y in rb))
    return numerator / denominator if denominator else None


def _row(case: str, condition: GelMACondition, properties: Any, response: Any, aggregate: Any) -> dict[str, Any]:
    means = aggregate.mean_metrics if aggregate is not None else {}
    stds = aggregate.std_metrics if aggregate is not None else {}
    return {
        "case": case,
        "concentration_wv_percent": condition.gelma_concentration_wv_percent,
        "dom_percent": condition.degree_of_methacrylation_percent,
        "effective_modulus_kpa": properties.effective_modulus_kpa,
        "commitment_rate_multiplier": response.commitment_rate_multiplier,
        "ha_total_mean": means.get("ha_total"),
        "ha_total_std": stds.get("ha_total"),
        "n_osteoblast_mean": means.get("n_osteoblast"),
        "collagen_total_mean": means.get("collagen_total"),
        "alp_total_mean": means.get("alp_total"),
        "rank_in_case": None,
    }


def _rank_rows(rows: list[dict[str, Any]], metric: str = "ha_total_mean") -> None:
    ordered = sorted(rows, key=lambda row: (row[metric] is None, -(row[metric] or 0.0)))
    for rank, row in enumerate(ordered, 1):
        row["rank_in_case"] = rank


def build_evaluator(*, material_model: Any, cell_model: Any, output_root: Path) -> ExperimentEvaluator:
    return ExperimentEvaluator(
        total_hours=672,
        initial_cells=72,
        seed=12345,
        output_root=output_root,
        objective_metric="ha_total",
        material_model=material_model,
        cell_response_model=cell_model,
        evaluation_seeds=EVALUATION_SEEDS,
        validation_seeds=VALIDATION_SEEDS,
        abm_config=ABMConfig(),
        field_config=FieldConfig(),
    )


def run_cell_response(args: argparse.Namespace, output_root: Path, conditions: list[GelMACondition]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    material = DataBackedGelMAPropertyModel.fit_from_csv(args.material_dataset, dataset_mode=args.dataset_mode, measurement_state=args.material_measurement_state)
    rows: list[dict[str, Any]] = []
    for case in CELL_RESPONSE_CASES:
        evaluator = build_evaluator(material_model=material, cell_model=hill_model(case), output_root=output_root / "simulations" / case)
        for index, condition in enumerate(conditions):
            properties = material.predict(condition)
            response = hill_model(case).predict(properties)
            aggregate = evaluator.evaluate_many(condition, trial_number=index, output_name=f"condition_{index:03d}")
            rows.append(_row(case, condition, properties, response, aggregate))
        _rank_rows([row for row in rows if row["case"] == case])
    baseline = {(row["concentration_wv_percent"], row["dom_percent"]): row["ha_total_mean"] for row in rows if row["case"] == "baseline"}
    correlations = {}
    for case in CELL_RESPONSE_CASES:
        current = {(row["concentration_wv_percent"], row["dom_percent"]): row["ha_total_mean"] for row in rows if row["case"] == case}
        keys = sorted(set(baseline) & set(current))
        correlations[case] = _spearman([baseline[key] for key in keys], [current[key] for key in keys])
    normalization = {
        case: hill_model(case).predict(MaterialProperties(10.0)).commitment_rate_multiplier
        for case in CELL_RESPONSE_CASES
    }
    return rows, {
        "rank_spearman_vs_baseline": correlations,
        "normalization_check_phi_at_10_kpa": normalization,
        "normalization_preserved": all(math.isclose(value, 1.0) for value in normalization.values()),
    }


def build_optimizer_command(*, dataset: Path, dataset_mode: str, measurement_state: str, output_root: Path, study_name: str, storage: str | None = None) -> list[str]:
    command = [sys.executable, "optuna_optimize.py", "--n-trials", "50", "--evaluation-runs", "5", "--validation-runs", "5", "--material-model", "dataset", "--material-dataset", str(dataset), "--dataset-mode", dataset_mode, "--material-measurement-state", measurement_state, "--output-root", str(output_root), "--study-name", study_name]
    if storage:
        command.extend(["--storage", storage])
    return command


def load_optimizer_summary(root: str | Path) -> dict[str, Any]:
    path = Path(root) / "optuna_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"optimizer summary not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    trials = load_trial_conditions(root)
    concentrations = [float(item["condition"]["gelma_concentration_wv_percent"]) for item in trials]
    dom_values = [float(item["condition"]["degree_of_methacrylation_percent"]) for item in trials]
    return {
        "root": str(root),
        "best_trial_number": payload.get("best_trial_number"),
        "best_condition": payload.get("best_condition"),
        "evaluation_ha_total_mean": payload.get("best_value"),
        "held_out_ha_total_mean": payload.get("validation", {}).get("objective_value"),
        "evaluation_metrics": payload.get("best_value"),
        "trial_count": len(trials),
        "trial_condition_distribution": {
            "concentration_min": min(concentrations),
            "concentration_max": max(concentrations),
            "concentration_mean": sum(concentrations) / len(concentrations),
            "dom_min": min(dom_values),
            "dom_max": max(dom_values),
            "dom_mean": sum(dom_values) / len(dom_values),
        },
    }


def run_material_mode(args: argparse.Namespace, output_root: Path, conditions: list[GelMACondition]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    for mode in ("all", "filtered"):
        model = DataBackedGelMAPropertyModel.fit_from_csv(args.material_dataset, dataset_mode=mode, measurement_state=args.material_measurement_state)
        models[mode] = model
        for condition in conditions:
            properties = model.predict(condition)
            response = HillStiffnessCellResponseModel().predict(properties)
            rows.append(_row(mode, condition, properties, response, None))
        _rank_rows([row for row in rows if row["case"] == mode], metric="effective_modulus_kpa")
    commands = {mode: build_optimizer_command(dataset=args.material_dataset, dataset_mode=mode, measurement_state=args.material_measurement_state, output_root=output_root / f"optimizer_{mode}", study_name=f"sensitivity-{output_root.name}-{mode}", storage=args.storage) for mode in models}
    optimizer_results = {}
    if args.optimizer_all_root:
        optimizer_results["all"] = load_optimizer_summary(args.optimizer_all_root)
    if args.optimizer_filtered_root:
        optimizer_results["filtered"] = load_optimizer_summary(args.optimizer_filtered_root)
    for mode, result in optimizer_results.items():
        condition_data = result.get("best_condition")
        if condition_data:
            best_condition = _condition_from_dict(condition_data)
            properties = models[mode].predict(best_condition)
            response = HillStiffnessCellResponseModel().predict(properties)
            result["effective_modulus_kpa"] = properties.effective_modulus_kpa
            result["commitment_rate_multiplier"] = response.commitment_rate_multiplier
    distributions = {}
    for mode in ("all", "filtered"):
        mode_rows = [row for row in rows if row["case"] == mode]
        distributions[mode] = {
            "concentration_min": min(row["concentration_wv_percent"] for row in mode_rows),
            "concentration_max": max(row["concentration_wv_percent"] for row in mode_rows),
            "concentration_mean": sum(row["concentration_wv_percent"] for row in mode_rows) / len(mode_rows),
            "dom_min": min(row["dom_percent"] for row in mode_rows),
            "dom_max": max(row["dom_percent"] for row in mode_rows),
            "dom_mean": sum(row["dom_percent"] for row in mode_rows) / len(mode_rows),
        }
    return rows, {
        "optimizer_commands": commands,
        "optimizer_results": optimizer_results,
        "condition_distribution": distributions,
        "models": {mode: asdict(model) for mode, model in models.items()},
        "note": "Optimizer commands are recorded but not executed by default; run them with optuna_optimize.py, then pass --optimizer-all-root and --optimizer-filtered-root to include their summaries.",
    }


def write_outputs(output_root: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "sensitivity_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in CSV_COLUMNS} for row in rows)
    summary = {"metadata": metadata, "rows": rows}
    (output_root / "sensitivity_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GelMA cell-response or material-dataset sensitivity analysis.")
    parser.add_argument("--mode", choices=("cell-response", "material-mode"), required=True)
    parser.add_argument("--source-runs", type=Path, required=True)
    parser.add_argument("--material-model", choices=("dataset",), default="dataset")
    parser.add_argument("--material-dataset", type=Path, required=True)
    parser.add_argument("--material-measurement-state", default="hydrated")
    parser.add_argument("--dataset-mode", choices=("all", "filtered"), default="all")
    parser.add_argument("--optimizer-all-root", type=Path)
    parser.add_argument("--optimizer-filtered-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--storage")
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    output_root = Path(args.output_root)
    if output_root.exists() and any(output_root.iterdir()):
        raise SystemExit(f"output folder is not empty; choose a new run name: {output_root}")
    trials = load_trial_conditions(args.source_runs)
    conditions = select_conditions(args.source_runs)
    if args.mode == "cell-response":
        rows, extra = run_cell_response(args, output_root, conditions)
    else:
        rows, extra = run_material_mode(args, output_root, conditions)
    metadata = {
        "mode": args.mode,
        "case_definitions": CELL_RESPONSE_CASES if args.mode == "cell-response" else {"all": {}, "filtered": {}},
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "validation_seeds": list(VALIDATION_SEEDS),
        "total_hours": 672,
        "initial_cells": 72,
        "fixed_protocol": {"exposure_time_seconds": 60.0, "light_intensity_mw_per_cm2": 6.9, "wavelength_nm": 365.0, "photoinitiator_concentration_wv_percent": 0.5},
        "material_model_name": "gelma-power-law-csv-v3",
        "dataset_mode": args.dataset_mode,
        "material_measurement_state": args.material_measurement_state,
        "material_dataset": str(args.material_dataset),
        "source_runs": str(args.source_runs),
        "source_trial_count": len(trials),
        "selected_condition_count": len(conditions),
        "field_config": asdict(FieldConfig()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    write_outputs(output_root, rows, metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
