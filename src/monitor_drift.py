import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from validate_data import DATA_PATH, FEATURE_COLUMNS, PROJECT_ROOT


SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "drift_demo.json"

DRIFT_THRESHOLD = 0.10


def numeric_distance(reference, current):
    """Maximum difference between two empirical cumulative distributions"""
    reference = np.sort(np.asarray(reference, dtype=float))
    current = np.sort(np.asarray(current, dtype=float))

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Both distributions must contain records.")

    if not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("Numeric measurements must be finite.")

    points = np.unique(np.concatenate([reference, current]))

    reference_cdf = (np.searchsorted(reference, points, side="right") / len(reference))
    current_cdf = (np.searchsorted(current, points, side="right") / len(current))

    return float(np.max(np.abs(reference_cdf - current_cdf)))


def categorical_distance(reference, current):
    """Total variation distance between category proportions"""
    reference = pd.Series(reference).value_counts(normalize=True)
    current = pd.Series(current).value_counts(normalize=True)

    categories = reference.index.union(current.index)

    difference = (reference.reindex(categories, fill_value=0) - current.reindex(categories, fill_value=0))

    return float(difference.abs().sum() / 2)


def compare_distributions(reference, current):
    if reference.empty or current.empty:
        raise ValueError("Reference and current batches must not be empty.")

    for frame in (reference, current):
        if not set(FEATURE_COLUMNS).issubset(frame.columns):
            raise ValueError("Required model input columns are missing.")

        if frame[FEATURE_COLUMNS].isna().any().any():
            raise ValueError("Model inputs must not contain missing values.")

    measurements = {}

    for feature in FEATURE_COLUMNS:
        if feature == "Type":
            distance = categorical_distance(reference[feature], current[feature])
            method = "total_variation_distance"
        else:
            distance = numeric_distance(reference[feature], current[feature])
            method = "empirical_cdf_max_distance"

        measurements[feature] = {"method": method,
                                 "distance": distance,
                                 "threshold": DRIFT_THRESHOLD,
                                 "flagged": distance >= DRIFT_THRESHOLD}

    return {"reference_records": len(reference),
            "current_records": len(current),
            "any_feature_flagged": any(item["flagged"] for item in measurements.values()),
            "features": measurements}


def main():
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))

    source_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if source_hash != splits["source_sha256"]:
        raise ValueError("Dataset hash differs from the frozen split source.")

    data = pd.read_csv(DATA_PATH).set_index("UDI")

    if not data.index.is_unique:
        raise ValueError("UDI values must be unique.")

    training_ids = splits["partitions"]["train"]

    reference = data.loc[training_ids, FEATURE_COLUMNS].copy()

    if len(reference) != len(training_ids):
        raise ValueError("Training reference coverage is incomplete.")

    baseline = reference.sample(n=1000,
                                replace=True,
                                random_state=42).reset_index(drop=True)

    shifted = baseline.copy()
    shifted["Air temperature [K]"] += 5.0
    shifted["Torque [Nm]"] *= 1.30

    comparisons = {"resampled_training_baseline": compare_distributions(reference, baseline),
                   "simulated_measurement_shift": compare_distributions(reference, shifted)}

    report = {"schema_version": 1,
        "source_sha256": source_hash,
        "reference_partition": "train",
        "demonstration_only": True,
        "drift_threshold": DRIFT_THRESHOLD,
        "comparisons": comparisons,
        "notes": ["Only training records are used in this demonstration.",
            "The baseline is resampled training data, not independent data.",
            "The shifted batch contains deliberately modified measurements.",
            "The 0.10 threshold is illustrative, not operationally validated.",
            "Feature drift does not establish a decline in model accuracy.",
            "Validation and test partitions are not used or modified."]}

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = REPORT_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(report, indent=2, allow_nan=False),
                              encoding="utf-8")
    temporary_path.replace(REPORT_PATH)

    for name, comparison in comparisons.items():
        print(f"\n{name}:")
        for feature, measurement in comparison["features"].items():
            status = "FLAG" if measurement["flagged"] else "OK"
            print(f"  {feature}: "
                  f"distance={measurement['distance']:.4f} [{status}]")

    print(f"\nSaved: {REPORT_PATH}")
    print("Frozen model, threshold, and test results remain unchanged.")


if __name__ == "__main__":
    main()
