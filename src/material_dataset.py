from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .material import GelMACondition, MaterialProperties

logger = logging.getLogger(__name__)

__all__ = [
    "MATERIAL_DATASET_COLUMNS",
    "MaterialTrainingRow",
    "load_material_rows",
    "DataBackedGelMAPropertyModel",
]


MATERIAL_DATASET_COLUMNS = (
    "dataset_id",
    "source_id",
    "gelatin_source",
    "gelatin_type",
    "bloom",
    "concentration_wv",
    "dom_percent",
    "uv_time_s",
    "uv_wavelength_nm",
    "uv_intensity_mw_cm2",
    "photoinitiator",
    "photoinitiator_concentration",
    "measurement_method",
    "measurement_state",
    "property_type",
    "property_value_kpa",
    "youngs_modulus_kpa",
    "property_sd_kpa",
    "n",
    "temperature_c",
    "notes",
)

REQUIRED_MATERIAL_DATASET_COLUMNS = tuple(
    column for column in MATERIAL_DATASET_COLUMNS if column != "youngs_modulus_kpa"
)


@dataclass(frozen=True, slots=True)
class MaterialTrainingRow:
    condition: GelMACondition
    property_value_kpa: float
    source_id: str
    dataset_id: str
    measurement_method: str
    measurement_state: str
    property_type: str


def _float(row: dict[str, str], column: str, *, required: bool = True) -> float:
    value = row.get(column, "").strip()
    if not value:
        if required:
            raise ValueError(f"missing required value '{column}'")
        return float("nan")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"invalid numeric value for '{column}': {value!r}") from exc


def load_material_rows(
    path: str | Path,
    *,
    measurement_method: str = "indentation",
    property_type: str = "Youngs_modulus",
    measurement_state: str = "hydrated",
) -> list[MaterialTrainingRow]:
    """Load rows with numeric raw and converted Young's modulus values."""

    rows: list[MaterialTrainingRow] = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [
            column
            for column in REQUIRED_MATERIAL_DATASET_COLUMNS
            if column not in (reader.fieldnames or [])
        ]
        if missing:
            raise ValueError(f"missing dataset columns: {', '.join(missing)}")

        for line_number, raw in enumerate(reader, start=2):
            method = raw["measurement_method"].strip()
            state = raw["measurement_state"].strip()
            source_property_type = raw["property_type"].strip()
            if state != measurement_state:
                continue
            try:
                condition = GelMACondition(
                    gelma_concentration_wv_percent=_float(raw, "concentration_wv"),
                    degree_of_methacrylation_percent=_float(raw, "dom_percent"),
                    exposure_time_seconds=_float(raw, "uv_time_s"),
                    light_intensity_mw_per_cm2=_float(raw, "uv_intensity_mw_cm2"),
                    wavelength_nm=_float(raw, "uv_wavelength_nm"),
                    photoinitiator_concentration_wv_percent=_float(
                        raw, "photoinitiator_concentration"
                    ),
                )
                raw_value = _float(raw, "property_value_kpa")
                value = _float(raw, "youngs_modulus_kpa")
            except ValueError:
                continue
            if raw_value != value:
                logger.info(
                    "line %s: using converted youngs_modulus_kpa=%s instead of "
                    "property_value_kpa=%s (property_type=%s, source_id=%s)",
                    line_number,
                    value,
                    raw_value,
                    source_property_type,
                    raw["source_id"].strip(),
                )
            rows.append(
                MaterialTrainingRow(
                    condition=condition,
                    property_value_kpa=value,
                    source_id=raw["source_id"].strip(),
                    dataset_id=raw["dataset_id"].strip(),
                    measurement_method=method or measurement_method,
                    measurement_state=state,
                    property_type=source_property_type,
                )
            )

    if not rows:
        raise ValueError(
            "no compatible material rows found for the requested measurement filters"
        )
    return rows


def _features(conditions: Iterable[GelMACondition]) -> np.ndarray:
    scales = np.array([10.0, 50.0, 60.0, 5.0, 365.0, 0.1])
    return np.asarray(
        [
            [
                condition.gelma_concentration_wv_percent,
                condition.degree_of_methacrylation_percent,
                condition.exposure_time_seconds,
                condition.light_intensity_mw_per_cm2,
                condition.wavelength_nm,
                condition.photoinitiator_concentration_wv_percent,
            ]
            for condition in conditions
        ],
        dtype=float,
    ) / scales


@dataclass(frozen=True, slots=True)
class DataBackedGelMAPropertyModel:
    """Linear material-property model fitted from compatible CSV rows."""

    intercept: float
    coefficients: tuple[float, ...]
    training_rows: int
    source_ids: tuple[str, ...]
    name: str = "gelma-linear-csv-v1"

    @classmethod
    def fit(cls, rows: Sequence[MaterialTrainingRow]) -> "DataBackedGelMAPropertyModel":
        if len(rows) < 2:
            raise ValueError("at least two compatible rows are required for fitting")
        design = np.column_stack((np.ones(len(rows)), _features(row.condition for row in rows)))
        target = np.asarray([row.property_value_kpa for row in rows], dtype=float)
        parameters, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        return cls(
            intercept=float(parameters[0]),
            coefficients=tuple(float(value) for value in parameters[1:]),
            training_rows=len(rows),
            source_ids=tuple(sorted({row.source_id for row in rows})),
        )

    @classmethod
    def fit_from_csv(cls, path: str | Path, **filters: str) -> "DataBackedGelMAPropertyModel":
        return cls.fit(load_material_rows(path, **filters))

    def predict(self, condition: GelMACondition) -> MaterialProperties:
        value = self.intercept + float(
            np.dot(_features([condition])[0], np.asarray(self.coefficients))
        )
        return MaterialProperties(
            effective_modulus_kpa=max(0.0, value),
            model_name=self.name,
        )
