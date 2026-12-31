import unittest
import tempfile
from dataclasses import replace
from pathlib import Path

from src.config import ABMConfig
from src.cell_response import HillStiffnessCellResponseModel, StiffnessCellResponseModel
from src.material import (
    GelMACondition,
    GelMAPropertyModel,
    MaterialProperties,
    Nichol2010GelMAPropertyModel,
)
from src.material_dataset import (
    DataBackedGelMAPropertyModel,
    MaterialDatasetLoadReport,
    load_material_rows,
)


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
            commit_k_hourly=0.1 * response.commitment_rate_multiplier,
        )

        self.assertAlmostEqual(
            effective_config.commit_k_hourly,
            0.1 * response.commitment_rate_multiplier,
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
        self.assertGreater(response.commitment_rate_multiplier, 1.0)

    def test_csv_uses_converted_youngs_modulus_across_measurements(self):
        header = (
            "dataset_id,source_id,gelatin_source,gelatin_type,bloom,"
            "concentration_wv,dom_percent,uv_time_s,uv_wavelength_nm,"
            "uv_intensity_mw_cm2,photoinitiator,photoinitiator_concentration,"
            "measurement_method,measurement_state,property_type,property_value,"
            "youngs_modulus_kpa,property_sd_kpa,n,temperature_c,notes\n"
        )
        row = "Miri2018,doi:example,fish,TypeA,300,{concentration},{dom},60,365,5,LAP,0.1,{method},hydrated,{target},{value},{youngs},1,3,37,\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "properties.csv"
            path.write_text(
                header
                + row.format(concentration=5, dom=50, method="indentation", target="Youngs_modulus", value=8, youngs=8)
                + row.format(concentration=10, dom=50, method="compression", target="compressive_modulus", value=99, youngs=16)
                + row.format(concentration=10, dom=75, method="compression", target="compressive_modulus", value=101, youngs=20)
                + row.format(concentration=10, dom=75, method="compression", target="compressive_modulus", value=102, youngs="")
                + row.format(concentration=15, dom=75, method="compression", target="compressive_modulus", value="", youngs=22),
                encoding="utf-8",
            )
            with self.assertLogs("src.material_dataset", level="INFO") as logs:
                rows = load_material_rows(path)
            fitted = DataBackedGelMAPropertyModel.fit(rows)

        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1].property_value, 99)
        self.assertEqual(rows[1].youngs_modulus_kpa, 16)
        self.assertTrue(any("using converted" in message for message in logs.output))
        self.assertIsNone(rows[3].property_value)
        self.assertEqual(fitted.training_rows, 4)
        self.assertEqual(fitted.source_ids, ("doi:example",))
        self.assertEqual(fitted.name, "gelma-power-law-csv-v3")
        self.assertNotEqual(fitted.concentration_exponent, 1.0)
        self.assertGreater(
            fitted.predict(GelMACondition(10, 50, 60)).effective_modulus_kpa,
            fitted.predict(GelMACondition(5, 50, 60)).effective_modulus_kpa,
        )

    def test_legacy_measurement_filters_are_accepted_but_ignored(self):
        header = (
            "dataset_id,source_id,gelatin_source,gelatin_type,bloom,"
            "concentration_wv,dom_percent,uv_time_s,uv_wavelength_nm,"
            "uv_intensity_mw_cm2,photoinitiator,photoinitiator_concentration,"
            "measurement_method,measurement_state,property_type,property_value,"
            "youngs_modulus_kpa,property_sd_kpa,n,temperature_c,notes\n"
        )
        row = (
            "Miri2018,doi:example,fish,TypeA,300,5,50,60,365,5,LAP,0.1,"
            "compression,hydrated,compressive_modulus,99,16,1,3,37,\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "properties.csv"
            path.write_text(header + row, encoding="utf-8")
            rows = load_material_rows(
                path,
                measurement_method="indentation",
                property_type="Youngs_modulus",
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].measurement_method, "compression")
        self.assertEqual(rows[0].property_type, "compressive_modulus")

    def test_all_mode_uses_valid_rows_across_sources_and_records_exclusions(self):
        header = (
            "dataset_id,source_id,gelatin_source,gelatin_type,bloom,"
            "concentration_wv,dom_percent,uv_time_s,uv_wavelength_nm,"
            "uv_intensity_mw_cm2,photoinitiator,photoinitiator_concentration,"
            "measurement_method,measurement_state,property_type,property_value,"
            "youngs_modulus_kpa,property_sd_kpa,n,temperature_c,notes\n"
        )
        row = (
            "{dataset},{source},fish,TypeA,300,{concentration},{dom},60,365,5,"
            "LAP,0.1,{method},{state},compressive_modulus,10,{youngs},1,3,37,\n"
        )
        content = header + "".join([
            row.format(dataset="A", source="doi:a", concentration=5, dom=50, method="compression", state="hydrated", youngs=10),
            row.format(dataset="B", source="doi:b", concentration=10, dom=60, method="rheology", state="dry", youngs=20),
            row.format(dataset="missing", source="doi:c", concentration=10, dom="", method="other", state="hydrated", youngs=20),
            row.format(dataset="text", source="doi:d", concentration="not-number", dom=60, method="other", state="hydrated", youngs=20),
            row.format(dataset="domain", source="doi:e", concentration=10, dom=60, method="other", state="hydrated", youngs=0),
            row.format(dataset="new", source="doi:new", concentration=15, dom=70, method="new-method", state="unknown", youngs=30),
        ])
        report = MaterialDatasetLoadReport()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "properties.csv"
            path.write_text(content, encoding="utf-8")
            with self.assertLogs("src.material_dataset", level="WARNING") as logs:
                rows = load_material_rows(path, report=report)

        self.assertEqual(len(rows), 3)
        self.assertEqual({row.source_id for row in rows}, {"doi:a", "doi:b", "doi:new"})
        self.assertEqual(report.total_rows, 6)
        self.assertEqual(report.read_successful_rows, 6)
        self.assertEqual(report.used_rows, 3)
        self.assertEqual(report.missing_value_exclusions, 1)
        self.assertEqual(report.numeric_conversion_failures, 1)
        self.assertEqual(report.domain_exclusions, 1)
        self.assertTrue(any("numeric_conversion" in message for message in logs.output))
        self.assertTrue(any("domain" in message for message in logs.output))

    def test_filtered_mode_preserves_method_property_and_state_filters(self):
        header = (
            "dataset_id,source_id,gelatin_source,gelatin_type,bloom,"
            "concentration_wv,dom_percent,uv_time_s,uv_wavelength_nm,"
            "uv_intensity_mw_cm2,photoinitiator,photoinitiator_concentration,"
            "measurement_method,measurement_state,property_type,property_value,"
            "youngs_modulus_kpa,property_sd_kpa,n,temperature_c,notes\n"
        )
        rows_text = (
            "A,doi:a,fish,A,300,5,50,60,365,5,LAP,0.1,compression,hydrated,Youngs_modulus,10,10,1,3,37,\n"
            "B,doi:b,fish,A,300,10,60,60,365,5,LAP,0.1,rheology,hydrated,Youngs_modulus,20,20,1,3,37,\n"
            "C,doi:c,fish,A,300,15,70,60,365,5,LAP,0.1,compression,dry,Youngs_modulus,30,30,1,3,37,\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "properties.csv"
            path.write_text(header + rows_text, encoding="utf-8")
            rows = load_material_rows(
                path,
                dataset_mode="filtered",
                measurement_method="compression",
                property_type="Youngs_modulus",
                measurement_state="hydrated",
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].dataset_id, "A")

    def test_nichol_model_matches_reference_surface_and_domain(self):
        model = Nichol2010GelMAPropertyModel()
        properties = model.predict(GelMACondition(10.0, 53.8, 60.0, 6.9, 365.0, 0.5))

        self.assertAlmostEqual(properties.effective_modulus_kpa, 9.3186, places=3)
        self.assertEqual(properties.warnings, ())
        with self.assertRaises(ValueError):
            model.predict(GelMACondition(10.0, 50.0, 60.0))

    def test_nichol_model_warns_when_extrapolation_is_allowed(self):
        properties = Nichol2010GelMAPropertyModel(strict_domain=False).predict(
            GelMACondition(10.0, 50.0, 60.0)
        )

        self.assertTrue(properties.warnings)

    def test_hill_model_matches_reference_and_is_monotonic(self):
        model = HillStiffnessCellResponseModel()
        at_reference = model.predict(MaterialProperties(10.0))
        at_high = model.predict(MaterialProperties(30.0))

        self.assertAlmostEqual(at_reference.commitment_rate_multiplier, 1.0)
        self.assertGreater(at_high.commitment_rate_multiplier, at_reference.commitment_rate_multiplier)


if __name__ == "__main__":
    unittest.main()
