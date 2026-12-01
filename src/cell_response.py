from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

from .material import MaterialProperties

__all__ = [
    "CellResponse",
    "CellResponseModel",
    "StiffnessCellResponseModel",
    "cell_response_metadata",
]


@dataclass(frozen=True, slots=True)
class CellResponse:
    """Cell-level response values consumed by the ABM adapter."""

    commitment_hazard_multiplier: float = 1.0
    model_name: str = "unknown"

    def __post_init__(self) -> None:
        if self.commitment_hazard_multiplier < 0.0:
            raise ValueError("commitment_hazard_multiplier must be non-negative")


class CellResponseModel(Protocol):
    """Interface for converting material properties into cell responses."""

    name: str

    def predict(self, properties: MaterialProperties) -> CellResponse:
        ...


@dataclass(frozen=True, slots=True)
class StiffnessCellResponseModel:
    """Baseline stiffness-to-commitment response model.

    Replace this model independently from the GelMA property predictor when a
    cell-response model has been calibrated.
    """

    reference_modulus_kpa: float = 15.0
    modulus_to_commitment_slope: float = 0.5
    name: str = "stiffness-commitment-baseline-v1"

    def predict(self, properties: MaterialProperties) -> CellResponse:
        if self.reference_modulus_kpa <= 0.0:
            raise ValueError("reference_modulus_kpa must be positive")
        multiplier = 1.0 + self.modulus_to_commitment_slope * (
            properties.effective_modulus_kpa / self.reference_modulus_kpa - 1.0
        )
        return CellResponse(
            commitment_hazard_multiplier=max(0.0, multiplier),
            model_name=self.name,
        )


def cell_response_metadata(
    response: CellResponse | None,
    model: CellResponseModel | None,
) -> Mapping[str, Any]:
    return {
        "response": asdict(response) if response is not None else None,
        "model": getattr(model, "name", None) if model is not None else None,
    }

