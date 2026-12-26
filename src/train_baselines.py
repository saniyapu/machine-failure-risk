"""Train fixed baseline models and evaluate on validation data only"""

import hashlib
import json
import sys
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from validate_data import (DATA_PATH, FEATURE_COLUMNS, NUMERIC_FEATURES, PROJECT_ROOT, TARGET_COLUMN, require)

SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"
MODEL_DIR = PROJECT_ROOT / "models" / "baselines"
REPORT_PATH = PROJECT_ROOT / "reports" / "baseline_validation.json"


def make_pipeline(classifier):
    preprocessing = ColumnTransformer(transformers=[("numeric", StandardScaler(), NUMERIC_FEATURES),
                                                    ("category", OneHotEncoder(handle_unknown="ignore"), ["Type"])],
                                                    remainder="drop")

    return Pipeline([("preprocessing", preprocessing),
                     ("classifier", classifier)])


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    return {"average_precision": float(average_precision_score(y_true, probabilities)),
            "roc_auc": float(roc_auc_score(y_true, probabilities)),
            "brier_score": float(brier_score_loss(y_true, probabilities)),
            "threshold": 0.5,
            "precision": float(precision_score(y_true, predictions, zero_division=0)),
            "recall": float(recall_score(y_true, predictions, zero_division=0)),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)}


def main():
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    require(source_hash == splits["source_sha256"],
            "Dataset changed after partitioning.")
    require(splits["features"] == FEATURE_COLUMNS,
            "Feature contract differs from the saved split.")
    require(splits["target"] == TARGET_COLUMN,
            "Target differs from the saved split.")

    data = pd.read_csv(DATA_PATH).set_index("UDI")
    require(data.index.is_unique, "UDI values must be unique.")

    train_ids = splits["partitions"]["train"]
    validation_ids = splits["partitions"]["validation"]

    require(set(train_ids).isdisjoint(validation_ids),
            "Training and validation IDs overlap.")
    require(set(train_ids + validation_ids).isdisjoint(splits["partitions"]["test"]),
            "Development IDs overlap the reserved test partition.")

    train = data.loc[train_ids]
    validation = data.loc[validation_ids]

    x_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]
    x_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[TARGET_COLUMN]

    require(set(y_train.unique()) == {0, 1} and set(y_validation.unique()) == {0, 1},
            "Training and validation must contain both classes.")

    classifiers = {"dummy": DummyClassifier(strategy="prior"),
                   "logistic_regression": LogisticRegression(class_weight="balanced",
                                                             solver="lbfgs",
                                                             max_iter=2000,
                                                             random_state=42),
                   "random_forest": RandomForestClassifier(n_estimators=300,
                                                           min_samples_leaf=3,
                                                           class_weight="balanced_subsample",
                                                           random_state=42,
                                                           n_jobs=1)}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    records = {}

    for name, classifier in classifiers.items():
        model = make_pipeline(classifier)
        model.fit(x_train, y_train)

        positive_index = list(model.classes_).index(1)
        probabilities = model.predict_proba(x_validation)[:, positive_index]

        metrics = calculate_metrics(y_validation, probabilities)

        model_path = MODEL_DIR / f"{name}.joblib"
        temporary_path = model_path.with_suffix(".joblib.tmp")
        joblib.dump(model, temporary_path)
        temporary_path.replace(model_path)

        records[name] = {"metrics": metrics,
                         "artifact": model_path.relative_to(PROJECT_ROOT).as_posix(),
                         "artifact_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}

        print(f"{name}: "
            f"AP={metrics['average_precision']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}, "
            f"Brier={metrics['brier_score']:.4f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}")

    report = {"source_sha256": source_hash,
        "splits_sha256": hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "training_records": len(train),
        "validation_records": len(validation),
        "validation_failures": int(y_validation.sum()),
        "validation_failure_rate": float(y_validation.mean()),
        "features": FEATURE_COLUMNS,
        "primary_comparison_metric": "average_precision",
        "models": records,
        "notes": ["Preprocessing is fitted on training records only.",
            "All classification metrics use threshold 0.5.",
            "Threshold selection and calibration are not completed.",
            "Average precision summarizes the precision-recall curve.",
            "Lower Brier scores indicate better probability accuracy.",
            "The reserved test partition was not evaluated."]}

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = REPORT_PATH.with_suffix(".json.tmp")
    temporary_report.write_text(json.dumps(report, indent=2) + "\n",
                                encoding="utf-8")
    temporary_report.replace(REPORT_PATH)

    print("Saved models:", MODEL_DIR)
    print("Saved report:", REPORT_PATH)
    print("Test partition remains reserved.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
