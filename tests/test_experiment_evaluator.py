import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.experiment_evaluator import ExperimentEvaluator
from src.material import GelMACondition


class FakeTrial:
    number = 3

    def __init__(self):
        self.user_attrs = {}

    def suggest_float(self, name, low, high):
        return (low + high) / 2.0

    def set_user_attr(self, name, value):
        self.user_attrs[name] = value


class FakeModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def seed_random(self, cells, width, height):
        self.seed_args = (cells, width, height)

    def run(self):
        return pd.DataFrame(
            [
                {"day": 0, "ha_total": 1.0, "alp_total": 2.0},
                {"day": 1, "ha_total": 4.5, "alp_total": 3.0},
            ]
        )


class ExperimentEvaluatorTests(unittest.TestCase):
    def test_evaluate_returns_final_objective_and_preserves_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = ExperimentEvaluator(
                total_hours=24,
                output_root=Path(directory),
                model_factory=FakeModel,
            )
            condition = GelMACondition(10.0, 53.8, 60.0)
            result = evaluator.evaluate(condition, trial_number=7)

        self.assertEqual(result.objective_value, 4.5)
        self.assertEqual(result.condition, condition)
        self.assertEqual(result.output_dir.name, "trial_00007")

    def test_objective_suggests_search_space_and_returns_maximization_value(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = ExperimentEvaluator(
                output_root=Path(directory),
                model_factory=FakeModel,
            )
            trial = FakeTrial()
            value = evaluator.objective(trial)

        self.assertEqual(value, 4.5)
        self.assertEqual(trial.user_attrs["objective_metric"], "ha_total")
        self.assertEqual(trial.user_attrs["condition"]["gelma_concentration_wv_percent"], 10.0)
        self.assertEqual(trial.user_attrs["seeds"], [12345, 12346, 12347, 12348, 12349])

    def test_evaluate_many_aggregates_metrics_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = ExperimentEvaluator(
                output_root=Path(directory),
                evaluation_seeds=(11, 12, 13),
                model_factory=FakeModel,
            )
            result = evaluator.evaluate_many(
                GelMACondition(10.0, 53.8, 60.0), trial_number=2
            )

            self.assertEqual(result.seeds, (11, 12, 13))
            self.assertEqual(result.objective_value, 4.5)
            self.assertEqual(result.mean_metrics["alp_total"], 3.0)
            self.assertEqual(result.std_metrics["ha_total"], 0.0)
            self.assertTrue((result.output_dir / "aggregate.json").exists())

    def test_validate_uses_separate_validation_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = ExperimentEvaluator(
                output_root=Path(directory),
                validation_seeds=(101, 102),
                model_factory=FakeModel,
            )
            result = evaluator.validate(GelMACondition(10.0, 53.8, 60.0))

            self.assertEqual(result.seeds, (101, 102))
            self.assertTrue(result.output_dir.name.startswith("validation"))


if __name__ == "__main__":
    unittest.main()
