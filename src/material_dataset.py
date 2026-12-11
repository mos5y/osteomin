
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .material import (
    GelMACondition,
    MaterialProperties,
    MaterialPropertyModel,
)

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
    "property_value",
    "youngs_modulus_kpa",
    "property_sd_kpa",
    "n",
    "temperature_c",
    "notes",
)

# Only columns required by the loader and predictor.
REQUIRED_MATERIAL_DATASET_COLUMNS = (
    "dataset_id",
    "source_id",
    "concentration_wv",
    "dom_percent",
    "uv_time_s",
    "uv_wavelength_nm",
    "uv_intensity_mw_cm2",
    "photoinitiator_concentration",
    "measurement_method",
    "measurement_state",
    "property_type",
    "property_value",
    "youngs_modulus_kpa",
)

# Reference scales used to normalize input features.
FEATURE_SCALES = np.array(
    [10.0, 50.0, 60.0, 5.0, 365.0, 0.1],
    dtype=float,
)

FEATURE_NAMES = (
    "GelMA concentration (w/v%)",
    "Degree of methacrylation (%)",
    "UV exposure time (s)",
    "Light intensity (mW/cm2)",
    "Wavelength (nm)",
    "Photoinitiator concentration (w/v%)",
)


@dataclass(frozen=True, slots=True)
class MaterialTrainingRow:
    """One experimentally sourced material-property training row."""

    condition: GelMACondition

    # Original measurement reported by the source.
    # Its unit is not assumed to be kPa.
    property_value: float

    # Manually calculated / converted Young's modulus.
    # This is always the training target in kPa.
    youngs_modulus_kpa: float

    source_id: str
    dataset_id: str
    measurement_method: str
    measurement_state: str
    property_type: str


def _float(
    row: dict[str, str],
    column: str,
    *,
    required: bool = True,
) -> float:
    value = row.get(column, "").strip()

    if not value:
        if required:
            raise ValueError(f"missing required value '{column}'")
        return float("nan")

    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(
            f"invalid numeric value for '{column}': {value!r}"
        ) from exc

    if not np.isfinite(result):
        raise ValueError(
            f"non-finite numeric value for '{column}': {value!r}"
        )

    return result


def load_material_rows(
    path: str | Path,
    *,
    measurement_method: str | None = None,
    property_type: str | None = None,
    measurement_state: str = "hydrated",
) -> list[MaterialTrainingRow]:
    """Load compatible GelMA rows using manually supplied Young's modulus.

    Measurement method and original property type do not determine
    compatibility. The optional method and property arguments are retained
    for CLI/API compatibility and intentionally ignored as filters. A row is
    accepted when it has a valid Young's modulus in kPa and valid required
    experimental conditions.
    """

    del measurement_method, property_type

    rows: list[MaterialTrainingRow] = []

    with Path(path).open(
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        reader = csv.DictReader(handle)

        missing = [
            column
            for column in REQUIRED_MATERIAL_DATASET_COLUMNS
            if column not in (reader.fieldnames or [])
        ]

        if missing:
            raise ValueError(
                "missing dataset columns: " + ", ".join(missing)
            )

        for line_number, raw in enumerate(reader, start=2):
            state = raw["measurement_state"].strip()

            # Retain the existing measurement-state filter.
            if state != measurement_state:
                continue

            try:
                condition = GelMACondition(
                    gelma_concentration_wv_percent=_float(
                        raw, "concentration_wv"
                    ),
                    degree_of_methacrylation_percent=_float(
                        raw, "dom_percent"
                    ),
                    exposure_time_seconds=_float(
                        raw, "uv_time_s"
                    ),
                    light_intensity_mw_per_cm2=_float(
                        raw, "uv_intensity_mw_cm2"
                    ),
                    wavelength_nm=_float(
                        raw, "uv_wavelength_nm"
                    ),
                    photoinitiator_concentration_wv_percent=_float(
                        raw, "photoinitiator_concentration"
                    ),
                )

                original_value = _float(
                    raw, "property_value"
                )

                youngs_modulus = _float(
                    raw, "youngs_modulus_kpa"
                )

            except ValueError as exc:
                logger.warning(
                    "line %s: skipping incompatible row: %s",
                    line_number,
                    exc,
                )
                continue

            if original_value != youngs_modulus:
                logger.info(
                    "line %s: using converted youngs_modulus_kpa=%s instead of "
                    "property_value=%s (property_type=%s, source_id=%s)",
                    line_number,
                    youngs_modulus,
                    original_value,
                    raw["property_type"].strip(),
                    raw["source_id"].strip(),
                )

            rows.append(
                MaterialTrainingRow(
                    condition=condition,
                    property_value=original_value,
                    youngs_modulus_kpa=youngs_modulus,
                    source_id=raw["source_id"].strip(),
                    dataset_id=raw["dataset_id"].strip(),
                    measurement_method=raw[
                        "measurement_method"
                    ].strip(),
                    measurement_state=state,
                    property_type=raw["property_type"].strip(),
                )
            )

    if not rows:
        raise ValueError(
            "no compatible material rows found "
            "for the requested measurement state"
        )

    logger.info(
        "Loaded %d compatible GelMA material rows "
        "(measurement_state=%s, methods=%s)",
        len(rows),
        measurement_state,
        sorted({row.measurement_method for row in rows}),
    )

    return rows


def _features(
    conditions: Iterable[GelMACondition],
) -> np.ndarray:
    """Convert GelMA conditions into normalized feature vectors."""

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
    ) / FEATURE_SCALES


@dataclass(frozen=True, slots=True)
class DataBackedGelMAPropertyModel(MaterialPropertyModel):
    """Replaceable linear GelMA property model fitted from CSV data."""

    intercept: float
    coefficients: tuple[float, ...]
    training_rows: int
    source_ids: tuple[str, ...]
    name: str = "gelma-linear-csv-v2"

    @classmethod
    def fit(
        cls,
        rows: Sequence[MaterialTrainingRow],
    ) -> DataBackedGelMAPropertyModel:

        if len(rows) < 2:
            raise ValueError(
                "at least two compatible rows are required for fitting"
            )

        design = np.column_stack(
            (
                np.ones(len(rows)),
                _features(row.condition for row in rows),
            )
        )

        # Always train against manually supplied Young's modulus in kPa.
        target = np.asarray(
            [row.youngs_modulus_kpa for row in rows],
            dtype=float,
        )

        parameters, _, rank, singular_values = np.linalg.lstsq(
            design,
            target,
            rcond=None,
        )

        model = cls(
            intercept=float(parameters[0]),
            coefficients=tuple(
                float(value) for value in parameters[1:]
            ),
            training_rows=len(rows),
            source_ids=tuple(
                sorted({row.source_id for row in rows})
            ),
        )

        model._log_equation(rank, singular_values)

        return model

    @classmethod
    def fit_from_csv(
        cls,
        path: str | Path,
        **filters: str,
    ) -> DataBackedGelMAPropertyModel:
        return cls.fit(load_material_rows(path, **filters))

    def _log_equation(
        self,
        rank: int,
        singular_values: np.ndarray,
    ) -> None:
        """Log the fitted equation in normalized and original units."""

        normalized_terms = [
            f"({coef:+.8g}) * ({name} / {scale:g})"
            for coef, name, scale in zip(
                self.coefficients,
                FEATURE_NAMES,
                FEATURE_SCALES,
            )
        ]

        normalized_equation = (
            f"E[kPa] = {self.intercept:+.8g} "
            + " ".join(normalized_terms)
        )

        # Convert normalized coefficients into coefficients
        # expressed in the original input units.
        physical_coefficients = (
            np.asarray(self.coefficients, dtype=float)
            / FEATURE_SCALES
        )

        physical_terms = [
            f"({coef:+.8g}) * {name}"
            for coef, name in zip(
                physical_coefficients,
                FEATURE_NAMES,
            )
        ]

        physical_equation = (
            f"E[kPa] = {self.intercept:+.8g} "
            + " ".join(physical_terms)
        )

        logger.info(
            "Fitted GelMA material-property model:\n"
            "  model_name: %s\n"
            "  training_rows: %d\n"
            "  source_ids: %s\n"
            "  target: youngs_modulus_kpa\n"
            "  rank: %d / %d\n"
            "  singular_values: %s\n"
            "  normalized_equation:\n    %s\n"
            "  physical_unit_equation:\n    %s",
            self.name,
            self.training_rows,
            self.source_ids,
            rank,
            len(self.coefficients) + 1,
            singular_values.tolist(),
            normalized_equation,
            physical_equation,
        )

    def predict(
        self,
        condition: GelMACondition,
    ) -> MaterialProperties:
        """Predict effective Young's modulus in kPa."""

        value = self.intercept + float(
            np.dot(
                _features([condition])[0],
                np.asarray(self.coefficients),
            )
        )

        return MaterialProperties(
            effective_modulus_kpa=max(0.0, value),
            model_name=self.name,
        )
