"""Select an alert threshold on validation data and freeze the policy"""

import csv
import hashlib
import json
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from validate_data import (DATA_PATH, FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN, require)

TARGET_RECALL = 0.80

SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"
BASELINE_REPORT = PROJECT_ROOT / "reports" / "baseline_validation.json"
POLICY_PATH = PROJECT_ROOT / "models" / "decision_policy.json"
TABLE_PATH = PROJECT_ROOT / "reports" / "threshold_validation.csv"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))

    require(sha256(DATA_PATH) == splits["source_sha256"] == baseline["source_sha256"],
            "Dataset hash differs between saved artifacts.")
    require(sha256(SPLITS_PATH) == baseline["splits_sha256"],
            "Saved partitions differ from baseline training.")
    require(sklearn.__version__ == baseline["sklearn_version"],
            "Scikit-learn version differs from model training.")
    require(splits["features"] == FEATURE_COLUMNS and splits["target"] == TARGET_COLUMN,
            "Feature or target contract differs.")

    record = baseline["models"]["random_forest"]
    model_path = PROJECT_ROOT / record["artifact"]

    require(sha256(model_path) == record["artifact_sha256"],
            "Random Forest artifact differs from its training report.")

    validation_ids = splits["partitions"]["validation"]
    require(set(validation_ids).isdisjoint(splits["partitions"]["train"]),
            "Validation records overlap training records.")
    require(set(validation_ids).isdisjoint(splits["partitions"]["test"]),
            "Validation records overlap test records.")

    data = pd.read_csv(DATA_PATH).set_index("UDI")
    require(data.index.is_unique, "UDI values must be unique.")

    validation = data.loc[validation_ids]
    features = validation[FEATURE_COLUMNS]
    labels = validation[TARGET_COLUMN].to_numpy(dtype=int)

    require(set(np.unique(labels)) == {0, 1},
            "Validation must contain both target classes.")

    # Load only the locally generated, hash-verified model
    model = joblib.load(model_path)
    positive_index = list(model.classes_).index(1)
    scores = model.predict_proba(features)[:, positive_index]

    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(),
            "Model produced invalid scores.")

    positive = labels == 1
    negative = labels == 0
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())

    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))

    rows = []

    for threshold in thresholds:
        alerts = scores >= threshold

        tp = int((alerts & positive).sum())
        fp = int((alerts & negative).sum())
        fn = positive_count - tp
        tn = negative_count - fp

        rows.append({"threshold": float(threshold),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / positive_count,
            "false_positive_rate": fp / negative_count,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "alerts": tp + fp})

    eligible = [row for row in rows
                if row["recall"] >= TARGET_RECALL]
    require(bool(eligible), "No threshold meets the recall target.")

    # Fewest false alerts, then more detected failures
    # then the higher threshold if the decisions are identical
    selected = min(eligible,
                   key=lambda row: (row["false_positives"],
                                    -row["true_positives"],
                                    -row["threshold"]))

    default_metrics = next(row for row in rows if row["threshold"] == 0.5)

    policy = {"schema_version": 1,
        "model_name": "random_forest",
        "model_artifact": record["artifact"],
        "model_sha256": record["artifact_sha256"],
        "source_sha256": splits["source_sha256"],
        "splits_sha256": baseline["splits_sha256"],
        "sklearn_version": sklearn.__version__,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "threshold": selected["threshold"],
        "comparison_operator": ">=",
        "score_type": "uncalibrated_model_score",
        "selection": {"partition": "validation",
                      "target_recall": TARGET_RECALL,
                      "objective": ("Minimize false positives while meeting recall target; "
                                    "break ties by more true positives, then higher threshold.")},
        "validation_records": len(validation),
        "validation_failures": positive_count,
        "selected_validation_metrics": selected,
        "default_threshold_metrics": default_metrics,
        "notes": ["The recall target is a demonstration policy.",
                  "Validation-selected performance is optimistic.",
                  "The recall target is not guaranteed on unseen data.",
                  "Scores are not established real-world failure probabilities.",
                  "Sigmoid calibration was not retained after validation review.",
                  "The test partition was not evaluated."]}

    POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Prevent silently changing a policy after it has been frozen
    if POLICY_PATH.exists():
        existing = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        require(existing == policy,
                "A different policy already exists. Review before replacing.")

    temporary_table = TABLE_PATH.with_suffix(".csv.tmp")
    with temporary_table.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    temporary_table.replace(TABLE_PATH)

    temporary_policy = POLICY_PATH.with_suffix(".json.tmp")
    temporary_policy.write_text(json.dumps(policy, indent=2) + "\n",
                                encoding="utf-8")
    temporary_policy.replace(POLICY_PATH)

    print(f"Selected threshold: {selected['threshold']:.8f}")
    print(f"Validation precision: {selected['precision']:.3f}")
    print(f"Validation recall: {selected['recall']:.3f}")
    print("Detected failures:",
          f"{selected['true_positives']}/{positive_count}")
    print("Missed failures:", selected["false_negatives"])
    print("False alerts:", selected["false_positives"])
    print("Total alerts:", selected["alerts"])
    print(f"Default 0.5 threshold: "
        f"recall={default_metrics['recall']:.3f}, "
        f"false alerts={default_metrics['false_positives']}")
    print("Saved policy:", POLICY_PATH)
    print("Saved threshold table:", TABLE_PATH)
    print("Test partition remains reserved.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
