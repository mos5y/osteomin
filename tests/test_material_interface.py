import unittest
import tempfile
from dataclasses import replace
from pathlib import Path

from src.config import ABMConfig
from src.cell_response import StiffnessCellResponseModel
from src.material import GelMACondition, GelMAPropertyModel
from src.material_dataset import DataBackedGelMAPropertyModel, load_material_rows


class MaterialInterfaceTests(unittest.TestCase):
    def test_property_model_returns_framework_output(self):
        condition = GelMACondition(10.0, 50.0, 60.0)
        properties = GelMAPropertyModel().predict(condition)

        self.assertGreater(properties.effective_modulus_kpa, 0.0)
        self.assertEqual(properties.model_name, "gelma-baseline-v1")

    def test_material_multiplier_can_be_applied_to_abm_config(self):
        condition = GelMACondition(10.0, 50.0, 60.0)
        material_model = GelMAPropertyModel()
        response_model = StiffnessCellResponseModel(modulus_to_commitment_slope=1.0)
        properties = material_model.predict(condition)
        response = response_model.predict(properties)
        effective_config = replace(
            ABMConfig(commit_k_hourly=0.1),
            commit_k_hourly=0.1 * response.commitment_hazard_multiplier,
        )

        self.assertAlmostEqual(
            effective_config.commit_k_hourly,
            0.1 * response.commitment_hazard_multiplier,
        )

    def test_material_and_response_models_are_independently_replaceable(self):
        class FixedMaterialModel:
            name = "fixed-material"

            def predict(self, condition):
                from src.material import MaterialProperties

                return MaterialProperties(30.0, model_name=self.name)

        material = FixedMaterialModel()
        properties = material.predict(GelMACondition(1.0, 1.0, 1.0))
        response = StiffnessCellResponseModel().predict(properties)

        self.assertEqual(properties.model_name, "fixed-material")
        self.assertGreater(response.commitment_hazard_multiplier, 1.0)

    def test_csv_rows_are_filtered_and_fitted_without_mixing_measurements(self):
        header = (
            "dataset_id,source_id,gelatin_source,gelatin_type,bloom,"
            "concentration_wv,dom_percent,uv_time_s,uv_wavelength_nm,"
            "uv_intensity_mw_cm2,photoinitiator,photoinitiator_concentration,"
            "measurement_method,measurement_state,property_type,property_value_kpa,"
            "property_sd_kpa,n,temperature_c,notes\n"
        )
        row = "Miri2018,doi:example,fish,TypeA,300,{concentration},50,60,365,5,LAP,0.1,{method},hydrated,{target},{value},1,3,37,\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "properties.csv"
            path.write_text(
                header
                + row.format(concentration=5, method="indentation", target="Youngs_modulus", value=8)
                + row.format(concentration=10, method="indentation", target="Youngs_modulus", value=16)
                + row.format(concentration=10, method="compression", target="Youngs_modulus", value=99),
                encoding="utf-8",
            )
            rows = load_material_rows(path)
            fitted = DataBackedGelMAPropertyModel.fit(rows)

        self.assertEqual(len(rows), 2)
        self.assertEqual(fitted.training_rows, 2)
        self.assertEqual(fitted.source_ids, ("doi:example",))
        self.assertGreater(
            fitted.predict(GelMACondition(10, 50, 60)).effective_modulus_kpa,
            fitted.predict(GelMACondition(5, 50, 60)).effective_modulus_kpa,
        )


if __name__ == "__main__":
    unittest.main()

