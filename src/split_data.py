"""Create reproducible partitions using the synthetic record order"""

import hashlib
import json
import sys
import pandas as pd
from validate_data import (DATA_PATH, FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN, require)

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "split_summary.json"
VALIDATION_PATH = PROJECT_ROOT / "reports" / "data_validation.json"


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(content, indent=2) + "\n",
                              encoding="utf-8")
    temporary_path.replace(path)


def main():
    validation = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))

    source_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    require(source_hash == validation["source_sha256"],
            "Dataset changed. Run validation again.")
    require(validation["status"] in {"PASS", "PASS_WITH_WARNINGS"},
            "Dataset validation did not pass.")

    data = pd.read_csv(DATA_PATH).sort_values("UDI").reset_index(drop=True)

    require(len(data) == 10_000, "Expected 10,000 records.")
    require(data["UDI"].is_unique, "UDI values must be unique.")

    partitions = {"train": data.iloc[:6000].copy(),
                  "validation": data.iloc[6000:8000].copy(),
                  "test": data.iloc[8000:].copy()}

    id_sets = {name: set(partition["UDI"].astype(int))
               for name, partition in partitions.items()}

    names = list(partitions)

    for position, left in enumerate(names):
        for right in names[position + 1:]:
            require(id_sets[left].isdisjoint(id_sets[right]),
                    f"Record overlap between {left} and {right}.")

    require(set.union(*id_sets.values()) == set(data["UDI"].astype(int)),
            "Partitions do not cover the entire dataset.")

    # Prevent identical feature rows from crossing partitions
    feature_sets = {name: set(partition[FEATURE_COLUMNS].itertuples(index=False, name=None))
                    for name, partition in partitions.items()}

    for position, left in enumerate(names):
        for right in names[position + 1:]:
            require(feature_sets[left].isdisjoint(feature_sets[right]),
                    f"Identical model inputs cross {left} and {right}.")

    summary = {}

    for name, partition in partitions.items():
        counts = partition[TARGET_COLUMN].value_counts()

        require(set(counts.index) == {0, 1},
                f"{name} does not contain both target classes.")

        summary[name] = {
            "records": len(partition),
            "non_failures": int(counts.get(0, 0)),
            "failures": int(counts.get(1, 0)),
            "failure_rate": float(partition[TARGET_COLUMN].mean()),
            "first_udi": int(partition["UDI"].min()),
            "last_udi": int(partition["UDI"].max())}

    split_definition = {"schema_version": 1,
                        "source_sha256": source_hash,
                        "strategy": "contiguous_udi_60_20_20",
                        "features": FEATURE_COLUMNS,
                        "target": TARGET_COLUMN,
                        "partitions": {name: partition["UDI"].astype(int).tolist()
                                       for name, partition in partitions.items()}}

    # Rerunning must not silently replace a different split
    if OUTPUT_PATH.exists():
        existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        require(existing == split_definition,
                "A different split already exists. Review it before replacing.")

    save_json(OUTPUT_PATH, split_definition)

    report = {"source_sha256": source_hash,
              "strategy": split_definition["strategy"],
              "partitions": summary,
              "record_overlap": 0,
              "cross_partition_identical_inputs": 0,
              "limitations": ["UDI is a synthetic record identifier, not a timestamp.",
                              "This does not establish separation between real machines.",
                              "Original target labels, including inconsistencies, are retained."]}

    save_json(REPORT_PATH, report)

    for name, details in summary.items():
        print(f"{name.upper()}: {details['records']:,} records, "
              f"{details['failures']} failures, "
              f"failure rate {details['failure_rate']:.2%}")

    print("PASS: complete coverage and no record overlap.")
    print("PASS: no identical model inputs cross partitions.")
    print("Saved:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
