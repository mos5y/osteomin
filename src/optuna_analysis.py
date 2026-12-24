from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment_evaluator import ExperimentEvaluator
from .material import GelMACondition
from .viz import COLORS, PLOT_STYLE, _save_figure, _set_white

PARAMETER_FIELDS = {
    "gelma_concentration_wv_percent": "gelma_concentration_wv_percent",
    "degree_of_methacrylation_percent": "degree_of_methacrylation_percent",
    "exposure_time_seconds": "exposure_time_seconds",
    "light_intensity_mw_per_cm2": "light_intensity_mw_per_cm2",
    "wavelength_nm": "wavelength_nm",
    "photoinitiator_concentration_wv_percent": "photoinitiator_concentration_wv_percent",
}
PARAMETER_LABELS = {
    "gelma_concentration_wv_percent": "GelMA concentration (w/v%)",
    "degree_of_methacrylation_percent": "Degree of methacrylation (%)",
    "exposure_time_seconds": "UV exposure (s)",
    "light_intensity_mw_per_cm2": "Light intensity (mW/cm²)",
    "wavelength_nm": "Wavelength (nm)",
    "photoinitiator_concentration_wv_percent": "Photoinitiator (%)",
}
METRIC_COLORS = {
    "ha_total": "#b45309",
    "alp_total": "#2563eb",
    "collagen_total": "#059669",
}


def completed_trials_dataframe(study: Any) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for trial in study.trials:
        state = getattr(trial.state, "name", str(trial.state))
        if state != "COMPLETE" or trial.value is None:
            continue
        row: dict[str, Any] = {
            "number": int(trial.number),
            "objective": float(trial.value),
        }
        row.update({f"param_{key}": float(value) for key, value in trial.params.items()})
        metrics = trial.user_attrs.get("mean_metrics", {})
        row.update({f"metric_{key}": float(value) for key, value in metrics.items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("number") if rows else pd.DataFrame()


def _save(fig: plt.Figure, output_dir: Path, name: str) -> None:
    _save_figure(fig, output_dir, name)
    plt.close(fig)


def plot_trial_history(frame: pd.DataFrame, output_dir: Path) -> None:
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    _set_white(ax)
    ax.scatter(frame["number"], frame["objective"], color="#94a3b8", s=22, alpha=0.75, label="Trial")
    best = frame["objective"].cummax()
    ax.plot(frame["number"], best, color=COLORS["ob"], lw=PLOT_STYLE["line_width"], label="Best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean HA total")
    ax.set_title("Optuna objective history")
    ax.legend(frameon=False)
    _save(fig, output_dir, "01_trial_history")


def plot_parameter_trends(frame: pd.DataFrame, output_dir: Path) -> None:
    parameter_columns = [column for column in frame if column.startswith("param_")]
    if not parameter_columns:
        return
    columns = 2
    rows = int(np.ceil(len(parameter_columns) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(10.2, 3.2 * rows), squeeze=False)
    for axis, column in zip(axes.flat, parameter_columns):
        _set_white(axis)
        axis.scatter(frame[column], frame["objective"], c=frame["objective"], cmap="YlOrBr", s=28, alpha=0.85)
        axis.set_xlabel(PARAMETER_LABELS.get(column.removeprefix("param_"), column))
        axis.set_ylabel("Mean HA total")
        axis.set_title("Objective trend")
    for axis in axes.flat[len(parameter_columns):]:
        axis.set_visible(False)
    fig.tight_layout(pad=0.8)
    _save(fig, output_dir, "02_parameter_trends")


def plot_metric_trends(frame: pd.DataFrame, output_dir: Path) -> None:
    metric_columns = [
        column for column in ("metric_ha_total", "metric_alp_total", "metric_collagen_total")
        if column in frame
    ]
    if not metric_columns:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    _set_white(ax)
    for column in metric_columns:
        name = column.removeprefix("metric_")
        ax.plot(frame["number"], frame[column], marker="o", ms=3, lw=1.5, label=name, color=METRIC_COLORS.get(name))
    ax.set_xlabel("Trial")
    ax.set_ylabel("Final cumulative value")
    ax.set_title("Trial outcomes by matrix component")
    ax.legend(frameon=False)
    _save(fig, output_dir, "03_metric_trends")


def plot_importance(study: Any, output_dir: Path) -> dict[str, float]:
    importances: dict[str, float] = {}
    try:
        import optuna

        importances = dict(optuna.importance.get_param_importances(study))
    except (ImportError, ValueError, RuntimeError):
        return importances
    if not importances:
        return importances
    names = list(importances)[::-1]
    values = [importances[name] for name in names]
    fig, ax = plt.subplots(figsize=(7.0, max(3.4, 0.45 * len(names) + 1.0)))
    _set_white(ax)
    ax.barh(names, values, color="#0f766e", alpha=0.9)
    ax.set_xlabel("Relative importance")
    ax.set_title("Optuna parameter importance")
    ax.set_xlim(0.0, max(values) * 1.15 if values else 1.0)
    _save(fig, output_dir, "04_parameter_importance")
    return importances


def plot_pairwise_heatmap(frame: pd.DataFrame, output_dir: Path) -> None:
    x_name = "param_gelma_concentration_wv_percent"
    y_name = "param_degree_of_methacrylation_percent"
    if x_name not in frame or y_name not in frame or len(frame) < 3:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    _set_white(ax)
    scatter = ax.scatter(frame[x_name], frame[y_name], c=frame["objective"], cmap="YlOrBr", s=64, edgecolors="white", linewidths=0.4)
    ax.set_xlabel(PARAMETER_LABELS[x_name.removeprefix("param_")])
    ax.set_ylabel(PARAMETER_LABELS[y_name.removeprefix("param_")])
    ax.set_title("GelMA condition landscape")
    fig.colorbar(scatter, ax=ax, label="Mean HA total")
    _save(fig, output_dir, "05_condition_landscape")


def _condition_value(condition: GelMACondition, parameter: str) -> float:
    return float(getattr(condition, PARAMETER_FIELDS[parameter]))


def local_sensitivity(
    evaluator: ExperimentEvaluator,
    condition: GelMACondition,
    parameters: Iterable[str],
    *,
    relative_step: float,
    seeds: tuple[int, ...],
    output_dir: Path,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    base = evaluator.evaluate_many(condition, seeds=seeds, output_name="sensitivity_baseline")
    for parameter in parameters:
        center = _condition_value(condition, parameter)
        if center <= 0.0:
            continue
        low = center * (1.0 - relative_step)
        high = center * (1.0 + relative_step)
        values: dict[str, Any] = {"parameter": parameter, "baseline": center}
        for label, value in (("low", low), ("high", high)):
            perturbed = replace(condition, **{PARAMETER_FIELDS[parameter]: value})
            result = evaluator.evaluate_many(
                perturbed,
                seeds=seeds,
                output_name=f"sensitivity_{parameter}_{label}",
            )
            values[label] = value
            values[f"ha_{label}"] = result.mean_metrics.get("ha_total", np.nan)
            values[f"alp_{label}"] = result.mean_metrics.get("alp_total", np.nan)
            values[f"collagen_{label}"] = result.mean_metrics.get("collagen_total", np.nan)
        values["ha_baseline"] = base.mean_metrics.get("ha_total", np.nan)
        values["ha_slope"] = (values["ha_high"] - values["ha_low"]) / (values["high"] - values["low"])
        values["ha_elasticity"] = ((values["ha_high"] - values["ha_low"]) / values["ha_baseline"]) / (2.0 * relative_step) if values["ha_baseline"] else np.nan
        rows.append(values)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame.to_csv(output_dir / "local_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, max(3.4, 0.45 * len(frame) + 1.0)))
    _set_white(ax)
    plot_frame = frame.sort_values("ha_elasticity")
    ax.barh(
        [PARAMETER_LABELS.get(name, name) for name in plot_frame["parameter"]],
        plot_frame["ha_elasticity"],
        color=["#2563eb" if value >= 0 else "#d55e00" for value in plot_frame["ha_elasticity"]],
    )
    ax.axvline(0.0, color=COLORS["ink"], lw=0.9)
    ax.set_xlabel("HA elasticity around best condition")
    ax.set_title("Local sensitivity of HA outcome")
    _save(fig, output_dir, "06_local_sensitivity")
    return frame


def analyze_study(
    study: Any,
    output_dir: str | Path,
    *,
    evaluator: ExperimentEvaluator | None = None,
    local_step: float = 0.1,
    local_seeds: tuple[int, ...] = (22345, 22346, 22347),
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = completed_trials_dataframe(study)
    frame.to_csv(output_dir / "trials.csv", index=False)
    if frame.empty:
        raise ValueError("study has no completed trials")
    plot_trial_history(frame, output_dir)
    plot_parameter_trends(frame, output_dir)
    plot_metric_trends(frame, output_dir)
    plot_pairwise_heatmap(frame, output_dir)
    importances = plot_importance(study, output_dir)
    local_frame = pd.DataFrame()
    if evaluator is not None:
        best_condition = evaluator.condition_from_trial(study.best_trial)
        local_frame = local_sensitivity(
            evaluator,
            best_condition,
            [name for name in PARAMETER_FIELDS if f"param_{name}" in frame],
            relative_step=local_step,
            seeds=local_seeds,
            output_dir=output_dir,
        )
    summary = {
        "study_name": study.study_name,
        "completed_trials": int(len(frame)),
        "best_trial_number": int(study.best_trial.number),
        "best_value": float(study.best_value),
        "parameter_importance": importances,
        "local_sensitivity": local_frame.to_dict(orient="records"),
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    return summary
