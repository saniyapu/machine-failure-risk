"""Tests for input validation and frozen-model inference"""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from predict import INPUT_COLUMNS, POLICY_PATH, Predictor, validate_input
from validate_data import DATA_PATH, PROJECT_ROOT


VALID_INPUT = {"product_type": "L",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0}


class InputValidationTests(unittest.TestCase):
    def test_valid_input_is_preserved_without_mutation(self):
        payload = copy.deepcopy(VALID_INPUT)
        original = copy.deepcopy(payload)

        cleaned = validate_input(payload)

        self.assertEqual(cleaned, VALID_INPUT)
        self.assertEqual(payload, original)

    def test_non_object_inputs_are_rejected(self):
        for payload in (None, [], "example", 123):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    validate_input(payload)

    def test_missing_fields_are_rejected(self):
        for field in VALID_INPUT:
            payload = copy.deepcopy(VALID_INPUT)
            del payload[field]

            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "Missing fields"):
                    validate_input(payload)

    def test_unexpected_fields_are_rejected(self):
        for field in ("Machine failure", "TWF", "UDI", "extra"):
            payload = {**VALID_INPUT, field: 1}

            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "Unexpected fields"):
                    validate_input(payload)

    def test_invalid_product_types_are_rejected(self):
        for value in ("X", "l", "", None, 1, True, []):
            payload = {**VALID_INPUT, "product_type": value}

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_input(payload)

    def test_invalid_numeric_values_are_rejected(self):
        numeric_fields = set(VALID_INPUT) - {"product_type"}
        invalid_values = (True, False, None, "42", [], float("nan"), float("inf"), float("-inf"))

        for field in numeric_fields:
            for value in invalid_values:
                payload = {**VALID_INPUT, field: value}

                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        validate_input(payload)

    def test_physical_sign_constraints(self):
        numeric_fields = set(VALID_INPUT) - {"product_type"}

        for field in numeric_fields:
            payload = {**VALID_INPUT, field: -1}

            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_input(payload)

        for field in numeric_fields - {"tool_wear_min"}:
            payload = {**VALID_INPUT, field: 0}

            with self.subTest(field=field, value=0):
                with self.assertRaises(ValueError):
                    validate_input(payload)

        self.assertEqual(validate_input(VALID_INPUT)["tool_wear_min"], 0)

    def test_fractional_integer_fields_are_rejected(self):
        for field in ("rotational_speed_rpm", "tool_wear_min"):
            payload = {**VALID_INPUT, field: 1.5}

            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "whole number"):
                    validate_input(payload)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = Predictor()

    def test_predictions_are_repeatable(self):
        first = self.predictor.predict(VALID_INPUT)
        second = self.predictor.predict(VALID_INPUT)

        self.assertEqual(first, second)
        self.assertEqual(first["score_type"], "uncalibrated_model_score")
        self.assertIs(type(first["alert"]), bool)
        self.assertGreaterEqual(first["model_score"], 0)
        self.assertLessEqual(first["model_score"], 1)

    def test_matches_archived_alert_and_non_alert_predictions(self):
        predictions_path = (PROJECT_ROOT / "reports" / "test_predictions.csv")

        with predictions_path.open(encoding="utf-8", newline="") as source:
            archived = list(csv.DictReader(source))

        # Verify both decision outcomes without fitting or tuning anything
        selected = []

        for outcome in (0, 1):
            candidates = [row for row in archived
                          if int(row["alert"]) == outcome]
            self.assertGreaterEqual(len(candidates), 2)
            selected.extend(candidates[:2])

        data = pd.read_csv(DATA_PATH).set_index("UDI")

        for saved in selected:
            udi = int(saved["UDI"])
            row = data.loc[udi]

            payload = {name: (str(row[column])
                              if name == "product_type"
                              else float(row[column]))
                              for name, column in INPUT_COLUMNS.items()}

            with self.subTest(udi=udi):
                actual = self.predictor.predict(payload)

                self.assertAlmostEqual(actual["model_score"],
                                       float(saved["score"]),
                                       places=12)
                self.assertEqual(actual["alert"], bool(int(saved["alert"])))


class ArtifactProtectionTests(unittest.TestCase):
    def test_changed_model_hash_is_rejected_before_loading(self):
        policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        policy["model_sha256"] = "0" * 64

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")

            with patch("predict.joblib.load") as loader:
                with self.assertRaisesRegex(ValueError, "Model hash differs"):
                    Predictor(path)

                loader.assert_not_called()

    def test_external_model_path_is_rejected_before_loading(self):
        policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as temporary:
            policy["model_artifact"] = str(Path(temporary) / "outside.joblib")

            path = Path(temporary) / "policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")

            with patch("predict.joblib.load") as loader:
                with self.assertRaisesRegex(ValueError, "inside the project"):
                    Predictor(path)

                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
