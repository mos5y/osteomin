import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.cell_response import HillStiffnessCellResponseModel
from src.material import MaterialProperties
from sensitivity_analysis import (
    CELL_RESPONSE_CASES,
    CSV_COLUMNS,
    load_trial_conditions,
    select_conditions,
    write_outputs,
)


class SensitivityAnalysisTests(unittest.TestCase):
    def test_case_definition_has_five_cases(self):
        self.assertEqual(set(CELL_RESPONSE_CASES), {"baseline", "e50_low", "e50_high", "n_low", "n_high"})

    def test_baseline_hill_response_is_normalized_at_10_kpa(self):
        model = HillStiffnessCellResponseModel(**CELL_RESPONSE_CASES["baseline"])
        self.assertAlmostEqual(model.predict(MaterialProperties(10.0)).commitment_rate_multiplier, 1.0)

    def test_existing_optimizer_folder_loads_all_trial_aggregates(self):
        root = Path("optimizer_runs/gelma-search-all-20261231")
        expected = len(list(root.glob("trial_*/aggregate.json")))
        trials = load_trial_conditions(root)
        self.assertEqual(len(trials), expected)
        self.assertGreater(len(trials), 0)
        self.assertGreaterEqual(len(select_conditions(root)), 10)

    def test_output_csv_and_json_have_required_shape(self):
        row = {column: None for column in CSV_COLUMNS}
        row.update({"case": "baseline", "concentration_wv_percent": 10.0, "dom_percent": 67.6})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_outputs(output, [row], {"mode": "test"})
            with (output / "sensitivity_table.csv").open(newline="", encoding="utf-8") as handle:
                table = list(csv.DictReader(handle))
            summary = json.loads((output / "sensitivity_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(list(table[0]), list(CSV_COLUMNS))
        self.assertEqual(summary["metadata"]["mode"], "test")
        self.assertEqual(summary["rows"][0]["case"], "baseline")


if __name__ == "__main__":
    unittest.main()
