from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from math import exp, isfinite
from typing import Any, Mapping, Protocol

__all__ = [
    "GelMACondition",
    "MaterialProperties",
    "MaterialPropertyModel",
    "GelMAPropertyModel",
    "Nichol2010GelMAPropertyModel",
]


@dataclass(frozen=True, slots=True)
class GelMACondition:
    """Experimental material conditions passed to a property model."""

    gelma_concentration_wv_percent: float
    degree_of_methacrylation_percent: float
    exposure_time_seconds: float
    light_intensity_mw_per_cm2: float = 5.0
    wavelength_nm: float = 365.0
    photoinitiator_concentration_wv_percent: float = 0.1

    def __post_init__(self) -> None:
        for name in (
            "gelma_concentration_wv_percent",
            "degree_of_methacrylation_percent",
            "exposure_time_seconds",
            "light_intensity_mw_per_cm2",
            "wavelength_nm",
            "photoinitiator_concentration_wv_percent",
        ):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True, slots=True)
class MaterialProperties:
    """Model output used by the simulator boundary."""

    effective_modulus_kpa: float
    model_name: str = "unknown"
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.effective_modulus_kpa < 0.0:
            raise ValueError("effective_modulus_kpa must be non-negative")


class MaterialPropertyModel(Protocol):
    """Interface implemented by replaceable GelMA property predictors."""

    name: str

    def predict(self, condition: GelMACondition) -> MaterialProperties:
        ...


@dataclass(frozen=True, slots=True)
class GelMAPropertyModel:
    """Small, replaceable baseline model for framework integration.

    This is intentionally a transparent baseline, not a validated literature
    fit. Replace it with a fitted predictor without changing OsteoModel.
    """

    reference_modulus_kpa: float = 15.0
    concentration_exponent: float = 2.0
    degree_exponent: float = 1.0
    exposure_saturation_seconds: float = 60.0
    name: str = "gelma-baseline-v1"

    def predict(self, condition: GelMACondition) -> MaterialProperties:
        concentration_factor = max(condition.gelma_concentration_wv_percent / 10.0, 0.0)
        degree_factor = max(condition.degree_of_methacrylation_percent / 50.0, 0.0)
        exposure_factor = 1.0 - exp(
            -condition.exposure_time_seconds / self.exposure_saturation_seconds
        )
        modulus = (
            self.reference_modulus_kpa
            * concentration_factor**self.concentration_exponent
            * degree_factor**self.degree_exponent
            * exposure_factor
        )
        return MaterialProperties(
            effective_modulus_kpa=max(0.0, modulus),
            model_name=self.name,
        )


@dataclass(frozen=True, slots=True)
class Nichol2010GelMAPropertyModel:
    """Nichol et al. (2010) concentration/DoM response-surface baseline.

    The fit is an in-sample response surface for the six representative
    compression-modulus values documented in the implementation specification.
    It is not a general model for other measurement methods or formulations.
    """

    coefficient_kpa: float = 0.134613441730734
    concentration_exponent: float = 2.1178518625906104
    degree_exponent: float = 1.0310941475380855
    strict_domain: bool = True
    reference_exposure_time_seconds: float = 60.0
    reference_light_intensity_mw_per_cm2: float = 6.9
    reference_photoinitiator_concentration_wv_percent: float = 0.5
    name: str = "gelma-nichol2010-response-surface-v1"

    def predict(self, condition: GelMACondition) -> MaterialProperties:
        concentration = condition.gelma_concentration_wv_percent
        degree = condition.degree_of_methacrylation_percent
        warnings: list[str] = []
        bounds = (
            5.0 <= concentration <= 15.0
            and 53.8 <= degree <= 81.4
        )
        if self.strict_domain and not bounds:
            raise ValueError(
                "Nichol2010 model input is outside its valid domain: "
                f"concentration={concentration:g} must be in [5, 15] and "
                f"DoM={degree:g} must be in [53.8, 81.4]"
            )
        if not bounds:
            warnings.append("prediction is outside the Nichol2010 calibration domain")
        if condition.exposure_time_seconds != self.reference_exposure_time_seconds:
            warnings.append(
                "exposure time differs from the Nichol2010 reference condition "
                f"({self.reference_exposure_time_seconds:g} s)"
            )
        if condition.light_intensity_mw_per_cm2 != self.reference_light_intensity_mw_per_cm2:
            warnings.append(
                "light intensity differs from the Nichol2010 reference condition "
                f"({self.reference_light_intensity_mw_per_cm2:g} mW/cm2)"
            )
        if condition.photoinitiator_concentration_wv_percent != self.reference_photoinitiator_concentration_wv_percent:
            warnings.append(
                "photoinitiator concentration differs from the Nichol2010 "
                f"reference condition ({self.reference_photoinitiator_concentration_wv_percent:g} % w/v)"
            )
        modulus = self.coefficient_kpa * concentration ** self.concentration_exponent * (degree / 100.0) ** self.degree_exponent
        return MaterialProperties(
            effective_modulus_kpa=max(0.0, modulus),
            model_name=self.name,
            warnings=tuple(warnings),
        )


def material_metadata(
    condition: GelMACondition | None,
    properties: MaterialProperties | None,
    model: MaterialPropertyModel | None,
) -> Mapping[str, Any]:
    metadata: dict[str, Any] = {
        "condition": asdict(condition) if condition is not None else None,
        "properties": asdict(properties) if properties is not None else None,
        "model": getattr(model, "name", None) if model is not None else None,
    }
    if model is not None and is_dataclass(model):
        metadata["model_parameters"] = asdict(model)
        metadata["model_parameters"].pop("name", None)
    else:
        metadata["model_parameters"] = None
    return metadata
