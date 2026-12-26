"""Validated inference using the frozen model and decision policy"""

import argparse
import hashlib
import json
import math
import sys
from numbers import Real
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from validate_data import FEATURE_COLUMNS, PROJECT_ROOT, require

POLICY_PATH = PROJECT_ROOT / "models" / "decision_policy.json"

INPUT_COLUMNS = {"product_type": "Type",
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]"}


def validate_input(payload):
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object.")

    expected = set(INPUT_COLUMNS)
    missing = expected - set(payload)
    unexpected = set(payload) - expected

    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    if unexpected:
        raise ValueError(f"Unexpected fields: {sorted(unexpected)}")

    product_type = payload["product_type"]

    if not isinstance(product_type, str) or product_type not in {"L", "M", "H"}:
        raise ValueError("product_type must be L, M, or H.")

    cleaned = {"product_type": product_type}

    for name in INPUT_COLUMNS:
        if name == "product_type":
            continue

        value = payload[name]

        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a number.")

        value = float(value)

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

        if name == "tool_wear_min":
            if value < 0:
                raise ValueError("tool_wear_min must be non-negative.")
        elif value <= 0:
            raise ValueError(f"{name} must be positive.")

        if name in {"rotational_speed_rpm", "tool_wear_min"}:
            if not value.is_integer():
                raise ValueError(f"{name} must be a whole number.")
            cleaned[name] = int(value)
        else:
            cleaned[name] = value

    return cleaned


class Predictor:
    def __init__(self, policy_path=POLICY_PATH):
        self.policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))

        require(self.policy["schema_version"] == 1,
                "Unsupported policy schema.")
        require(self.policy["features"] == FEATURE_COLUMNS,
                "Policy feature contract differs.")
        require(self.policy["sklearn_version"] == sklearn.__version__,
                "Scikit-learn version differs from model training.")
        require(self.policy["comparison_operator"] == ">=",
                "Unsupported threshold comparison.")
        require(self.policy["score_type"] == "uncalibrated_model_score",
                "Unexpected score type.")

        self.threshold = float(self.policy["threshold"])
        require(math.isfinite(self.threshold) and 0 <= self.threshold <= 1,
                "Invalid decision threshold.")

        model_path = (PROJECT_ROOT / self.policy["model_artifact"]).resolve()

        require(model_path.is_relative_to(PROJECT_ROOT.resolve()),
                "Model path must remain inside the project.")

        model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

        require(model_hash == self.policy["model_sha256"],
                "Model hash differs from the frozen policy.")

        # Only load the project's own hash-verified artifact
        self.model = joblib.load(model_path)

        require(list(self.model.classes_) == [0, 1],
                "Unexpected model classes.")

        self.model_id = model_hash[:12]

    def predict(self, payload):
        cleaned = validate_input(payload)

        row = {column: cleaned[name]
               for name, column in INPUT_COLUMNS.items()}
        frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)

        score = float(self.model.predict_proba(frame)[0, 1])

        require(math.isfinite(score) and 0 <= score <= 1,
                "Model produced an invalid score.")

        return {"model_id": self.model_id,
            "model_score": score,
            "score_type": "uncalibrated_model_score",
            "threshold": self.threshold,
            "alert": bool(score >= self.threshold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = Predictor().predict(payload)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
