"""Validate AI4I data without modifying the source dataset"""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from download_data import EXPECTED_COLUMNS, PROJECT_ROOT

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
MANIFEST_PATH = DATA_PATH.parent / "manifest.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_validation.json"

FEATURE_COLUMNS = ["Type", "Air temperature [K]", "Process temperature [K]",
                   "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

NUMERIC_FEATURES = FEATURE_COLUMNS[1:]
TARGET_COLUMN = "Machine failure"
ID_COLUMNS = ["UDI", "Product ID"]
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    require(digest == manifest["sha256"],
            "CSV hash differs from the download manifest.")

    data = pd.read_csv(DATA_PATH)

    require(data.columns.tolist() == EXPECTED_COLUMNS,
            "Unexpected column names or order.")
    require(len(data) == 10_000, "Expected 10,000 records.")
    require(not data.isna().any().any(),
            "Missing values detected.")

    for column in ["Product ID", "Type"]:
        require(data[column].astype(str).str.strip().ne("").all(),
                f"Blank values detected in {column}.")

    require(data["UDI"].is_unique, "UDI values are duplicated.")
    require(data["Product ID"].is_unique,
            "Product ID values are duplicated.")
    require(set(data["Type"].unique()) == {"L", "M", "H"},
            "Unexpected product types.")

    numeric_columns = (["UDI"] + NUMERIC_FEATURES + [TARGET_COLUMN] + FAILURE_MODE_COLUMNS)

    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="raise")
        require(np.isfinite(data[column].to_numpy(dtype=float)).all(),
                f"Non-finite values in {column}.")

    require(np.equal(data["UDI"], np.floor(data["UDI"])).all(),
            "UDI contains non-integer values.")
    require(set(data["UDI"]) == set(range(1, 10_001)),
            "UDI values do not cover 1 through 10,000.")

    for column in NUMERIC_FEATURES:
        if column == "Tool wear [min]":
            valid = data[column].ge(0).all()
        else:
            valid = data[column].gt(0).all()

        require(valid, f"Invalid physical values in {column}.")

    for column in [TARGET_COLUMN] + FAILURE_MODE_COLUMNS:
        require(data[column].isin([0, 1]).all(),
                f"{column} contains values other than 0 or 1.")

    require(set(data[TARGET_COLUMN].unique()) == {0, 1},
            "Both target classes must be present.")

    require(not set(FEATURE_COLUMNS) & set(ID_COLUMNS + FAILURE_MODE_COLUMNS + [TARGET_COLUMN]),
            "Model inputs include an identifier or target-derived column.")

    # Inspect discrepancies; never silently change the original labels
    any_failure_mode = data[FAILURE_MODE_COLUMNS].eq(1).any(axis=1)
    labelled_failure = data[TARGET_COLUMN].eq(1)

    mismatch_counts = {"failure_label_without_failure_mode": int((labelled_failure & ~any_failure_mode).sum()),
                       "failure_mode_without_failure_label": int((~labelled_failure & any_failure_mode).sum())}

    warnings = []

    if sum(mismatch_counts.values()):
        warnings.append("Machine failure labels disagree with the combined failure-mode "
                        "flags for some records. Preserve the original labels and "
                        "document this before modelling.")

    repeated_inputs = int(data.duplicated(subset=FEATURE_COLUMNS, keep=False).sum())

    if repeated_inputs:
        warnings.append("Some records share identical model inputs. Review these before defining training and test partitions.")

    class_counts = {str(int(label)): int(count)
                    for label, count in data[TARGET_COLUMN].value_counts().items()}

    report = {
        "status": "PASS_WITH_WARNINGS" if warnings else "PASS",
        "source_sha256": digest,
        "rows": len(data),
        "columns": len(data.columns),
        "synthetic": manifest["synthetic"],
        "missing_values": int(data.isna().sum().sum()),
        "class_counts": class_counts,
        "failure_rate": float(labelled_failure.mean()),
        "product_type_counts": {str(label): int(count) for label, count in data["Type"].value_counts().items()},
        "numeric_feature_summary": {column: {"minimum": float(data[column].min()),
                                             "maximum": float(data[column].max()),
                                             "mean": float(data[column].mean())}
                                             for column in NUMERIC_FEATURES},
        "records_with_repeated_model_inputs": repeated_inputs,
        "label_consistency": mismatch_counts,
        "model_contract": {"features": FEATURE_COLUMNS,
                           "target": TARGET_COLUMN,
                           "excluded_identifiers": ID_COLUMNS,
                           "excluded_failure_mode_labels": FAILURE_MODE_COLUMNS},
        "warnings": warnings}

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = REPORT_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(report, indent=2) + "\n",
                              encoding="utf-8")
    temporary_path.replace(REPORT_PATH)

    print("STATUS:", report["status"])
    print(f"Records: {len(data):,}")
    print("Target counts:", class_counts)
    print(f"Failure rate: {report['failure_rate']:.2%}")
    print("Repeated-input records:", repeated_inputs)
    print("Label consistency:", mismatch_counts)
    print("Model inputs:", FEATURE_COLUMNS)

    for warning in warnings:
        print("WARN:", warning)

    print("Saved:", REPORT_PATH)
    print("Original dataset remains unchanged.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(validate())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
