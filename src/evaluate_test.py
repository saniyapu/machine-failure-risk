"""Evaluate the frozen model and alert policy on the reserved test set"""

import csv
import hashlib
import json
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from validate_data import (DATA_PATH, FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN, require)

SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"
POLICY_PATH = PROJECT_ROOT / "models" / "decision_policy.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "test_evaluation.json"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "test_predictions.csv"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification_metrics(labels, scores, threshold):
    positive = labels == 1
    alerts = scores >= threshold

    tp = int((alerts & positive).sum())
    fp = int((alerts & ~positive).sum())
    fn = int((~alerts & positive).sum())
    tn = int((~alerts & ~positive).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {"threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)
               if precision + recall else 0.0),
        "false_positive_rate": fp / (fp + tn),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "alerts": tp + fp}


def print_summary(report):
    metrics = report["frozen_policy_metrics"]

    print(f"TEST: {report['records']:,} records")
    print("Actual failures:", report["failures"])
    print(f"Frozen threshold: {report['threshold']:.8f}")
    print(f"Average precision: {report['average_precision']:.4f}")
    print(f"ROC-AUC: {report['roc_auc']:.4f}")
    print(f"Brier score: {report['brier_score']:.4f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1: {metrics['f1']:.3f}")
    print("Detected failures:", metrics["true_positives"])
    print("Missed failures:", metrics["false_negatives"])
    print("False alerts:", metrics["false_positives"])
    print("Total alerts:", metrics["alerts"])
    print("Report:", REPORT_PATH)


def main():
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))

    model_path = PROJECT_ROOT / policy["model_artifact"]
    policy_hash = sha256(POLICY_PATH)

    require(sha256(DATA_PATH) == policy["source_sha256"] == splits["source_sha256"],
            "Dataset differs from the frozen policy.")
    require(sha256(SPLITS_PATH) == policy["splits_sha256"],
            "Partitions differ from the frozen policy.")
    require(sha256(model_path) == policy["model_sha256"],
            "Model differs from the frozen policy.")
    require(policy["sklearn_version"] == sklearn.__version__,
            "Scikit-learn version differs from model training.")
    require(policy["features"] == FEATURE_COLUMNS and policy["target"] == TARGET_COLUMN,
            "Feature or target contract differs.")
    require(policy["comparison_operator"] == ">=",
            "Unsupported alert comparison operator.")

    threshold = float(policy["threshold"])
    require(0 <= threshold <= 1, "Invalid threshold.")

    # Repeated runs show the existing evaluation instead of rescoring
    if REPORT_PATH.exists():
        existing = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        require(existing["policy_sha256"] == policy_hash,
                "A test evaluation exists for a different policy. "
                "Do not replace it during model tuning.")
        require(PREDICTIONS_PATH.is_file() and sha256(PREDICTIONS_PATH) == existing["predictions_sha256"],
                "Saved test predictions are missing or changed.")
        print("Showing the existing frozen-policy evaluation.")
        print_summary(existing)
        return 0

    test_ids = splits["partitions"]["test"]
    development_ids = (splits["partitions"]["train"] + splits["partitions"]["validation"])

    require(len(test_ids) == len(set(test_ids)),
            "Duplicate test IDs detected.")
    require(set(test_ids).isdisjoint(development_ids),
            "Test records overlap development records.")

    data = pd.read_csv(DATA_PATH).set_index("UDI")
    require(data.index.is_unique, "UDI values must be unique.")

    test = data.loc[test_ids]
    labels = test[TARGET_COLUMN].to_numpy(dtype=int)

    require(set(np.unique(labels)) == {0, 1},
            "Test partition must contain both classes.")

    model = joblib.load(model_path)
    positive_index = list(model.classes_).index(1)
    scores = model.predict_proba(test[FEATURE_COLUMNS])[:, positive_index]

    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(),
            "Model produced invalid scores.")

    metrics = classification_metrics(labels, scores, threshold)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_predictions = PREDICTIONS_PATH.with_suffix(".csv.tmp")

    with temporary_predictions.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["UDI", "actual_failure", "score", "alert"])

        for udi, label, score in zip(test_ids, labels, scores):
            writer.writerow([int(udi), int(label), float(score), int(score >= threshold)])

    temporary_predictions.replace(PREDICTIONS_PATH)

    report = {"schema_version": 1,
        "partition": "test",
        "policy_sha256": policy_hash,
        "source_sha256": policy["source_sha256"],
        "splits_sha256": policy["splits_sha256"],
        "model_sha256": policy["model_sha256"],
        "predictions_sha256": sha256(PREDICTIONS_PATH),
        "sklearn_version": sklearn.__version__,
        "records": len(test),
        "failures": int(labels.sum()),
        "failure_rate": float(labels.mean()),
        "threshold": threshold,
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "brier_score": float(brier_score_loss(labels, scores)),
        "frozen_policy_metrics": metrics,
        "default_threshold_reference": classification_metrics(labels, scores, 0.5),
        "notes": ["The model and alert threshold were fixed before evaluation.",
            "The default 0.5 threshold is a reference, not a tuning candidate.",
            "The validation recall target is not guaranteed on test data.",
            "Results concern synthetic records, not deployed machinery.",
            "Scores are uncalibrated model outputs.",
            "The original target labels were preserved."]}

    temporary_report = REPORT_PATH.with_suffix(".json.tmp")
    temporary_report.write_text(json.dumps(report, indent=2) + "\n",
                                encoding="utf-8")
    temporary_report.replace(REPORT_PATH)

    print_summary(report)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
