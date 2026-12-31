
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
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
    "MaterialDatasetLoadReport",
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
    [10.0, 50.0],
    dtype=float,
)

FEATURE_NAMES = (
    "GelMA concentration (w/v%)",
    "Degree of methacrylation (%)",
)


@dataclass(frozen=True, slots=True)
class MaterialTrainingRow:
    """One experimentally sourced material-property training row."""

    condition: GelMACondition

    # Original measurement reported by the source.
    # Its unit is not assumed to be kPa.
    property_value: float | None

    # Manually calculated / converted Young's modulus.
    # This is always the training target in kPa.
    youngs_modulus_kpa: float

    source_id: str
    dataset_id: str
    measurement_method: str
    measurement_state: str
    property_type: str


@dataclass
class MaterialDatasetLoadReport:
    """Auditable counters and row-level reasons from a CSV load."""

    total_rows: int = 0
    read_successful_rows: int = 0
    used_rows: int = 0
    missing_value_exclusions: int = 0
    numeric_conversion_failures: int = 0
    domain_exclusions: int = 0
    other_exclusions: int = 0
    excluded_rows: list[dict[str, object]] = field(default_factory=list)

    def exclude(self, line_number: int, raw: dict[str, str], reason: str) -> None:
        if reason == "missing_value":
            self.missing_value_exclusions += 1
        elif reason == "numeric_conversion":
            self.numeric_conversion_failures += 1
        elif reason == "domain":
            self.domain_exclusions += 1
        else:
            self.other_exclusions += 1
        self.excluded_rows.append({
            "line_number": line_number,
            "dataset_id": raw.get("dataset_id", "").strip(),
            "source_id": raw.get("source_id", "").strip(),
            "reason": reason,
        })


def _float(
    row: dict[str, str],
    column: str,
    *,
    required: bool = True,
) -> float | None:
    value = row.get(column, "").strip()

    if not value:
        if required:
            raise ValueError(f"missing required value '{column}'")
        return None

    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(
            f"invalid numeric value for '{column}': {value!r}"
        ) from exc

    if not np.isfinite(result):
        if not required:
            return None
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
    dataset_mode: str = "all",
    report: MaterialDatasetLoadReport | None = None,
) -> list[MaterialTrainingRow]:
    """Load training rows from a CSV with explicit selection semantics."""

    if dataset_mode not in {"all", "filtered"}:
        raise ValueError("dataset_mode must be 'all' or 'filtered'")

    load_report = report or MaterialDatasetLoadReport()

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
            load_report.total_rows += 1
            load_report.read_successful_rows += 1
            state = raw["measurement_state"].strip()

            if dataset_mode == "filtered" and (
                state != measurement_state
                or (
                    measurement_method is not None
                    and raw["measurement_method"].strip() != measurement_method
                )
                or (
                    property_type is not None
                    and raw["property_type"].strip() != property_type
                )
            ):
                load_report.exclude(line_number, raw, "filtered_out")
                logger.info(
                    "line %s: excluded (filtered_out; dataset_id=%s, source_id=%s)",
                    line_number, raw["dataset_id"].strip(), raw["source_id"].strip(),
                )
                continue

            try:
                concentration = _float(raw, "concentration_wv")
                degree = _float(raw, "dom_percent")
                exposure = _float(raw, "uv_time_s")
                intensity = _float(raw, "uv_intensity_mw_cm2")
                wavelength = _float(raw, "uv_wavelength_nm")
                initiator = _float(raw, "photoinitiator_concentration")
            except ValueError as exc:
                reason = "missing_value" if any(
                    marker in str(exc)
                    for marker in ("missing required value", "non-finite numeric value")
                ) else "numeric_conversion"
                load_report.exclude(line_number, raw, reason)
                logger.warning(
                    "line %s: excluded (%s; dataset_id=%s, source_id=%s): %s",
                    line_number, reason, raw["dataset_id"].strip(), raw["source_id"].strip(), exc,
                )
                continue

            target_text = raw["youngs_modulus_kpa"].strip()
            property_text = raw["property_value"].strip()
            property_type_value = raw["property_type"].strip().lower()
            if target_text:
                try:
                    youngs_modulus = _float(raw, "youngs_modulus_kpa")
                except ValueError as exc:
                    reason = "missing_value" if "non-finite numeric value" in str(exc) else "numeric_conversion"
                    load_report.exclude(line_number, raw, reason)
                    logger.warning("line %s: excluded (%s; dataset_id=%s, source_id=%s): %s", line_number, reason, raw["dataset_id"].strip(), raw["source_id"].strip(), exc)
                    continue
            elif property_text and "young" in property_type_value:
                try:
                    youngs_modulus = _float(raw, "property_value")
                except ValueError as exc:
                    reason = "missing_value" if "non-finite numeric value" in str(exc) else "numeric_conversion"
                    load_report.exclude(line_number, raw, reason)
                    logger.warning("line %s: excluded (%s; dataset_id=%s, source_id=%s): %s", line_number, reason, raw["dataset_id"].strip(), raw["source_id"].strip(), exc)
                    continue
            else:
                load_report.exclude(line_number, raw, "missing_value")
                logger.warning("line %s: excluded (missing_value; missing Young's modulus; dataset_id=%s, source_id=%s)", line_number, raw["dataset_id"].strip(), raw["source_id"].strip())
                continue

            original_value = None
            if property_text:
                try:
                    original_value = _float(raw, "property_value", required=False)
                except ValueError:
                    logger.info("line %s: property_value is not numeric; retaining Young's target", line_number)

            condition = GelMACondition(
                gelma_concentration_wv_percent=concentration,
                degree_of_methacrylation_percent=degree,
                exposure_time_seconds=exposure,
                light_intensity_mw_per_cm2=intensity,
                wavelength_nm=wavelength,
                photoinitiator_concentration_wv_percent=initiator,
            )
            if concentration <= 0 or degree <= 0 or youngs_modulus <= 0:
                load_report.exclude(line_number, raw, "domain")
                logger.warning("line %s: excluded (domain; power-law fit requires positive concentration, DoM, and Young's modulus; dataset_id=%s, source_id=%s)", line_number, raw["dataset_id"].strip(), raw["source_id"].strip())
                continue

            if original_value is not None and original_value != youngs_modulus:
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
            load_report.used_rows += 1

    if not rows:
        raise ValueError(
            "no compatible material rows found "
            "for the requested measurement state"
        )

    logger.info(
        "Material CSV load summary: total_rows=%d, read_successful_rows=%d, used_rows=%d, "
        "missing_value_exclusions=%d, numeric_conversion_failures=%d, "
        "domain_exclusions=%d, other_exclusions=%d, dataset_mode=%s",
        load_report.total_rows,
        load_report.read_successful_rows,
        len(rows),
        load_report.missing_value_exclusions,
        load_report.numeric_conversion_failures,
        load_report.domain_exclusions,
        load_report.other_exclusions,
        dataset_mode,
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
            ]
            for condition in conditions
        ],
        dtype=float,
    ) / FEATURE_SCALES


@dataclass(frozen=True, slots=True)
class DataBackedGelMAPropertyModel(MaterialPropertyModel):
    """Replaceable nonlinear GelMA property model fitted from CSV data."""

    coefficient_kpa: float
    concentration_exponent: float
    degree_exponent: float
    training_rows: int
    source_ids: tuple[str, ...]
    name: str = "gelma-power-law-csv-v3"

    @classmethod
    def fit(
        cls,
        rows: Sequence[MaterialTrainingRow],
    ) -> DataBackedGelMAPropertyModel:

        if len(rows) < 2:
            raise ValueError(
                "at least two compatible rows are required for fitting"
            )

        # Always train against manually supplied Young's modulus in kPa.
        target = np.asarray(
            [row.youngs_modulus_kpa for row in rows],
            dtype=float,
        )

        features = _features(row.condition for row in rows)
        if np.any(features <= 0.0) or np.any(target <= 0.0):
            raise ValueError(
                "nonlinear power-law fitting requires positive concentration, "
                "degree of methacrylation, and Young's modulus values"
            )

        # Fit the nonlinear power law in log space. This is equivalent to
        # fitting E = a * concentration^p * DoM^q without adding a SciPy
        # runtime dependency, while keeping all predictions in physical units.
        design = np.column_stack((
            np.ones(len(rows)),
            np.log(features),
        ))
        parameters, _, rank, _ = np.linalg.lstsq(
            design,
            np.log(target),
            rcond=None,
        )
        if rank < design.shape[1]:
            raise ValueError(
                "Rank-deficient material dataset: "
                f"rank={rank}, required={design.shape[1]}"
            )

        model = cls(
            coefficient_kpa=float(np.exp(parameters[0])),
            concentration_exponent=float(parameters[1]),
            degree_exponent=float(parameters[2]),
            training_rows=len(rows),
            source_ids=tuple(
                sorted({row.source_id for row in rows})
            ),
        )

        model._log_equation()

        return model

    @classmethod
    def fit_from_csv(
        cls,
        path: str | Path,
        **filters: str,
    ) -> DataBackedGelMAPropertyModel:
        return cls.fit(load_material_rows(path, **filters))

    def _log_equation(self) -> None:
        """Log the fitted nonlinear equation."""
        logger.info(
            "Fitted GelMA material-property model:\n"
            "  model_name: %s\n"
            "  training_rows: %d\n"
            "  source_ids: %s\n"
            "  target: youngs_modulus_kpa\n"
            "  normalized_equation: E[kPa] = %.8g * "
            "(concentration / 10)^%.8g * (DoM / 50)^%.8g",
            self.name,
            self.training_rows,
            self.source_ids,
            self.coefficient_kpa,
            self.concentration_exponent,
            self.degree_exponent,
        )

    def predict(
        self,
        condition: GelMACondition,
    ) -> MaterialProperties:
        """Predict effective Young's modulus in kPa."""

        concentration, degree = _features([condition])[0]
        value = self.coefficient_kpa * float(
            concentration**self.concentration_exponent
            * degree**self.degree_exponent
        )

        return MaterialProperties(
            effective_modulus_kpa=max(0.0, value),
            model_name=self.name,
        )
