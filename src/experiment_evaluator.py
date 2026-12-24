from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import math
import pandas as pd

from .cell_response import CellResponseModel, HillStiffnessCellResponseModel
from .config import ABMConfig, FieldConfig
from .material import (
    GelMACondition,
    MaterialPropertyModel,
    Nichol2010GelMAPropertyModel,
)

__all__ = [
    "GelMASearchSpace",
    "ExperimentResult",
    "AggregateExperimentResult",
    "ExperimentEvaluator",
]


class TrialLike(Protocol):
    number: int

    def suggest_float(self, name: str, low: float, high: float) -> float:
        ...


@dataclass(frozen=True, slots=True)
class GelMASearchSpace:
    concentration_wv_percent: tuple[float, float] = (5.0, 15.0)
    degree_of_methacrylation_percent: tuple[float, float] = (53.8, 81.4)
    exposure_time_seconds: tuple[float, float] = (60.0, 60.0)
    light_intensity_mw_per_cm2: tuple[float, float] = (6.9, 6.9)
    wavelength_nm: tuple[float, float] = (365.0, 365.0)
    photoinitiator_concentration_wv_percent: tuple[float, float] = (0.5, 0.5)


@dataclass(slots=True)
class ExperimentResult:
    condition: GelMACondition
    seed: int
    objective_value: float
    metrics: dict[str, float]
    timeseries: pd.DataFrame
    output_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AggregateExperimentResult:
    """Results from evaluating one condition across multiple random seeds."""

    condition: GelMACondition
    objective_metric: str
    objective_value: float
    mean_metrics: dict[str, float]
    std_metrics: dict[str, float]
    results: tuple[ExperimentResult, ...]
    output_dir: Path

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(result.seed for result in self.results)


ModelFactory = Callable[..., Any]


@dataclass(slots=True)
class ExperimentEvaluator:
    """Run one condition through material, cell-response, and OsteoMin models."""

    total_hours: int = 672
    initial_cells: int = 72
    seed: int = 12345
    output_root: Path = Path("optimizer_runs")
    objective_metric: str = "ha_total"
    abm_config: ABMConfig = field(default_factory=ABMConfig)
    field_config: FieldConfig = field(default_factory=FieldConfig)
    material_model: MaterialPropertyModel = field(
        default_factory=Nichol2010GelMAPropertyModel
    )
    cell_response_model: CellResponseModel = field(
        default_factory=HillStiffnessCellResponseModel
    )
    search_space: GelMASearchSpace = field(default_factory=GelMASearchSpace)
    evaluation_seeds: tuple[int, ...] | None = None
    validation_seeds: tuple[int, ...] | None = None
    model_factory: ModelFactory | None = None
    _evaluation_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.total_hours <= 0:
            raise ValueError("total_hours must be positive")
        if self.initial_cells < 0:
            raise ValueError("initial_cells must be non-negative")
        if not self.objective_metric:
            raise ValueError("objective_metric must not be empty")
        if self.evaluation_seeds is not None and not self.evaluation_seeds:
            raise ValueError("evaluation_seeds must not be empty")
        if self.validation_seeds is not None and not self.validation_seeds:
            raise ValueError("validation_seeds must not be empty")

    def evaluate(
        self,
        condition: GelMACondition,
        *,
        trial_number: int | None = None,
        seed: int | None = None,
        output_name: str | None = None,
    ) -> ExperimentResult:
        evaluation_id = (
            int(trial_number)
            if trial_number is not None
            else self._evaluation_count
        )
        self._evaluation_count += 1
        run_seed = self.seed + evaluation_id if seed is None else int(seed)
        directory_name = output_name or f"trial_{evaluation_id:05d}"
        output_dir = self.output_root / directory_name
        output_dir.mkdir(parents=True, exist_ok=True)

        model = self._build_model(output_dir, condition, run_seed)
        model.seed_random(self.initial_cells, self.abm_config.width, self.abm_config.height)
        timeseries = model.run()
        if timeseries.empty:
            raise RuntimeError("OsteoMin returned an empty timeseries")

        final_row = timeseries.iloc[-1]
        metrics = {
            str(column): float(value)
            for column, value in final_row.items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
        if self.objective_metric not in metrics:
            raise KeyError(
                f"objective metric '{self.objective_metric}' is not present in "
                f"OsteoMin output columns: {sorted(metrics)}"
            )
        properties = self.material_model.predict(condition)
        response = self.cell_response_model.predict(properties)
        metadata = {
            "effective_modulus_kpa": properties.effective_modulus_kpa,
            "commitment_rate_multiplier": response.commitment_rate_multiplier,
            "material_model_name": properties.model_name,
            "cell_response_model_name": response.model_name,
            "material_warnings": list(properties.warnings),
        }
        return ExperimentResult(
            condition=condition,
            seed=run_seed,
            objective_value=metrics[self.objective_metric],
            metrics=metrics,
            timeseries=timeseries,
            output_dir=output_dir,
            metadata=metadata,
        )

    def evaluate_many(
        self,
        condition: GelMACondition,
        *,
        seeds: tuple[int, ...] | list[int] | None = None,
        trial_number: int | None = None,
        output_name: str | None = None,
    ) -> AggregateExperimentResult:
        """Evaluate one condition repeatedly and aggregate final metrics.

        The same material and cell-response models are reused, while each
        simulation receives an independent random seed. The returned objective
        is the mean of the requested metric across seeds.
        """
        run_seeds = tuple(
            int(value)
            for value in (seeds if seeds is not None else self._default_evaluation_seeds())
        )
        if not run_seeds:
            raise ValueError("at least one evaluation seed is required")

        evaluation_id = (
            int(trial_number)
            if trial_number is not None
            else self._evaluation_count
        )
        self._evaluation_count += 1
        group_name = output_name or f"trial_{evaluation_id:05d}"
        group_dir = self.output_root / group_name
        results = tuple(
            self.evaluate(
                condition,
                trial_number=evaluation_id,
                seed=run_seed,
                output_name=f"{group_name}{'_' if group_name else ''}seed_{run_seed}",
            )
            for run_seed in run_seeds
        )

        metric_values: dict[str, list[float]] = {}
        for result in results:
            for name, value in result.metrics.items():
                metric_values.setdefault(name, []).append(value)
        mean_metrics = {
            name: float(pd.Series(values).mean())
            for name, values in metric_values.items()
        }
        std_metrics = {
            name: float(pd.Series(values).std(ddof=1)) if len(values) > 1 else 0.0
            for name, values in metric_values.items()
        }
        if self.objective_metric not in mean_metrics:
            raise KeyError(
                f"objective metric '{self.objective_metric}' is not present in "
                f"OsteoMin output columns: {sorted(mean_metrics)}"
            )
        aggregate = AggregateExperimentResult(
            condition=condition,
            objective_metric=self.objective_metric,
            objective_value=mean_metrics[self.objective_metric],
            mean_metrics=mean_metrics,
            std_metrics=std_metrics,
            results=results,
            output_dir=group_dir,
        )
        group_dir.mkdir(parents=True, exist_ok=True)
        self._write_aggregate(aggregate)
        return aggregate

    def validate(
        self,
        condition: GelMACondition,
        *,
        seeds: tuple[int, ...] | list[int] | None = None,
        trial_number: int | None = None,
    ) -> AggregateExperimentResult:
        """Evaluate a selected condition using held-out validation seeds."""
        validation_seeds = (
            tuple(int(value) for value in seeds)
            if seeds is not None
            else self._default_validation_seeds()
        )
        if not validation_seeds:
            raise ValueError("at least one validation seed is required")
        return self.evaluate_many(
            condition,
            seeds=validation_seeds,
            trial_number=trial_number,
            output_name=(
                f"validation_{int(trial_number):05d}"
                if trial_number is not None
                else "validation"
            ),
        )

    def objective(self, trial: TrialLike) -> float:
        """Optuna-compatible maximization objective."""
        condition = self.condition_from_trial(trial)
        result = self.evaluate_many(
            condition, trial_number=int(trial.number)
        )
        set_user_attr = getattr(trial, "set_user_attr", None)
        if set_user_attr is not None:
            set_user_attr("condition", asdict(condition))
            set_user_attr("objective_metric", result.objective_metric)
            set_user_attr("mean_metrics", result.mean_metrics)
            set_user_attr("std_metrics", result.std_metrics)
            set_user_attr("seeds", list(result.seeds))
        return result.objective_value

    def condition_from_trial(self, trial: TrialLike) -> GelMACondition:
        """Convert an Optuna-like trial into a material condition."""
        condition = GelMACondition(
            gelma_concentration_wv_percent=self._suggest_float(
                trial,
                "gelma_concentration_wv_percent",
                self.search_space.concentration_wv_percent,
            ),
            degree_of_methacrylation_percent=self._suggest_float(
                trial,
                "degree_of_methacrylation_percent",
                self.search_space.degree_of_methacrylation_percent,
            ),
            exposure_time_seconds=self._suggest_float(
                trial,
                "exposure_time_seconds",
                self.search_space.exposure_time_seconds,
            ),
            light_intensity_mw_per_cm2=self._suggest_float(
                trial,
                "light_intensity_mw_per_cm2",
                self.search_space.light_intensity_mw_per_cm2,
            ),
            wavelength_nm=self._suggest_float(
                trial, "wavelength_nm", self.search_space.wavelength_nm
            ),
            photoinitiator_concentration_wv_percent=self._suggest_float(
                trial,
                "photoinitiator_concentration_wv_percent",
                self.search_space.photoinitiator_concentration_wv_percent,
            ),
        )
        return condition

    @staticmethod
    def _suggest_float(
        trial: TrialLike, name: str, bounds: tuple[float, float]
    ) -> float:
        low, high = bounds
        if low > high:
            raise ValueError(f"invalid search bounds for {name}: {bounds}")
        if low == high:
            return float(low)
        return float(trial.suggest_float(name, low, high))

    def _build_model(
        self,
        output_dir: Path,
        condition: GelMACondition,
        run_seed: int,
    ) -> Any:
        factory = self.model_factory
        if factory is None:
            from .model import OsteoModel

            factory = OsteoModel
        return factory(
            outdir=output_dir,
            total_hours=self.total_hours,
            abm_cfg=replace(self.abm_config),
            field_cfg=replace(self.field_config),
            seed=run_seed,
            material_condition=condition,
            material_model=self.material_model,
            cell_response_model=self.cell_response_model,
        )

    def _default_evaluation_seeds(self) -> tuple[int, ...]:
        if self.evaluation_seeds is not None:
            return tuple(self.evaluation_seeds)
        return tuple(self.seed + offset for offset in range(5))

    def _default_validation_seeds(self) -> tuple[int, ...]:
        if self.validation_seeds is not None:
            return tuple(self.validation_seeds)
        return tuple(self.seed + 1000 + offset for offset in range(5))

    @staticmethod
    def _write_aggregate(result: AggregateExperimentResult) -> None:
        payload = {
            "condition": asdict(result.condition),
            "objective_metric": result.objective_metric,
            "objective_value": result.objective_value,
            "mean_metrics": result.mean_metrics,
            "std_metrics": result.std_metrics,
            "seeds": list(result.seeds),
            "runs": [
                {
                    "seed": item.seed,
                    "objective_value": item.objective_value,
                    "metrics": item.metrics,
                    "metadata": item.metadata,
                    "output_dir": str(item.output_dir),
                }
                for item in result.results
            ],
        }
        with (result.output_dir / "aggregate.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
