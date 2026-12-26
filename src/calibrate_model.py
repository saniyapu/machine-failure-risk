"""Compare a Random Forest before and after sigmoid calibration"""

import hashlib
import json
import sys
import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from train_baselines import calculate_metrics
from validate_data import (DATA_PATH, FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN, require)

SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"
BASELINE_REPORT = PROJECT_ROOT / "reports" / "baseline_validation.json"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "calibrated_random_forest.joblib"
OUTPUT_REPORT = PROJECT_ROOT / "reports" / "calibration_validation.json"


def positive_probabilities(model, features):
    positive_index = list(model.classes_).index(1)
    return model.predict_proba(features)[:, positive_index]


def main():
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    baseline_report = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))

    source_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    splits_hash = hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest()

    require(source_hash == splits["source_sha256"] == baseline_report["source_sha256"],
            "Dataset hash differs between saved artifacts.")
    require(splits_hash == baseline_report["splits_sha256"],
            "Saved partitions differ from baseline training.")
    require(splits["features"] == FEATURE_COLUMNS and splits["target"] == TARGET_COLUMN,
            "Saved feature or target contract differs.")
    require(baseline_report["sklearn_version"] == sklearn.__version__,
            "Scikit-learn version differs from baseline training.")

    data = pd.read_csv(DATA_PATH).set_index("UDI")
    require(data.index.is_unique, "UDI values must be unique.")

    training_ids = splits["partitions"]["train"]
    fit_ids = training_ids[:4800]
    calibration_ids = training_ids[4800:]
    validation_ids = splits["partitions"]["validation"]

    require(len(fit_ids) == 4800 and len(calibration_ids) == 1200,
            "Unexpected internal training partition sizes.")

    partitions = {"model_fit": fit_ids,
                  "calibration": calibration_ids,
                  "validation": validation_ids,
                  "test": splits["partitions"]["test"]}

    names = list(partitions)
    for position, left in enumerate(names):
        for right in names[position + 1:]:
            require(set(partitions[left]).isdisjoint(partitions[right]),
                    f"Overlapping records: {left} and {right}.")

    fit_data = data.loc[fit_ids]
    calibration_data = data.loc[calibration_ids]
    validation_data = data.loc[validation_ids]

    for name, frame in [("model_fit", fit_data),
                        ("calibration", calibration_data),
                        ("validation", validation_data)]:
        require(set(frame[TARGET_COLUMN].unique()) == {0, 1},
                f"{name} must contain both classes.")

    baseline_record = baseline_report["models"]["random_forest"]
    baseline_path = PROJECT_ROOT / baseline_record["artifact"]

    require(hashlib.sha256(baseline_path.read_bytes()).hexdigest() == baseline_record["artifact_sha256"],
            "Baseline model hash differs from its training report.")

    # Load only the locally generated artifact, then clone its settings
    # clone() discards the fitted state
    forest = clone(joblib.load(baseline_path))

    forest.fit(fit_data[FEATURE_COLUMNS],
               fit_data[TARGET_COLUMN])

    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(forest),
                                        method="sigmoid")

    calibrated.fit(calibration_data[FEATURE_COLUMNS],
                   calibration_data[TARGET_COLUMN])

    x_validation = validation_data[FEATURE_COLUMNS]
    y_validation = validation_data[TARGET_COLUMN]

    results = {"uncalibrated_4800": calculate_metrics(y_validation, positive_probabilities(forest, x_validation)),
               "sigmoid_calibrated_4800": calculate_metrics(y_validation, positive_probabilities(calibrated, x_validation))}

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = OUTPUT_MODEL.with_suffix(".joblib.tmp")
    joblib.dump(calibrated, temporary_model)
    temporary_model.replace(OUTPUT_MODEL)

    report = {"source_sha256": source_hash,
        "splits_sha256": splits_hash,
        "sklearn_version": sklearn.__version__,
        "model_fit_records": len(fit_data),
        "calibration_records": len(calibration_data),
        "model_fit_failures": int(fit_data[TARGET_COLUMN].sum()),
        "calibration_failures": int(calibration_data[TARGET_COLUMN].sum()),
        "validation_records": len(validation_data),
        "validation_failures": int(y_validation.sum()),
        "paired_comparison": results,
        "full_training_forest_reference": baseline_record["metrics"],
        "artifact": OUTPUT_MODEL.relative_to(PROJECT_ROOT).as_posix(),
        "artifact_sha256": hashlib.sha256(OUTPUT_MODEL.read_bytes()).hexdigest(),
        "notes": ["The paired models use the same 4,800-record fitted forest.",
                  "Only the sigmoid mapping uses the 1,200 calibration records.",
                  "The original baseline forest used all 6,000 training records.",
                  "Brier score measures probability accuracy, not calibration alone.",
                  "Classification metrics still use threshold 0.5.",
                  "The test partition was not evaluated."]}

    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = OUTPUT_REPORT.with_suffix(".json.tmp")
    temporary_report.write_text(json.dumps(report, indent=2) + "\n",
                                encoding="utf-8")
    temporary_report.replace(OUTPUT_REPORT)

    print(f"Model fitting: {len(fit_data):,} records, "
          f"{report['model_fit_failures']} failures")
    print(f"Calibration: {len(calibration_data):,} records, "
          f"{report['calibration_failures']} failures")

    for name, metrics in results.items():
        print(f"{name}: "
            f"AP={metrics['average_precision']:.4f}, "
            f"Brier={metrics['brier_score']:.4f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}")

    print("Saved model:", OUTPUT_MODEL)
    print("Saved report:", OUTPUT_REPORT)
    print("Test partition remains reserved.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
