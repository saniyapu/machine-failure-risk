"""Download the public AI4I dataset and record its provenance"""

import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

SOURCE_URL = ("https://archive.ics.uci.edu/static/public/601/"
              "ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset.zip")

EXPECTED_COLUMNS = ["UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
                    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure",
                    "TWF", "HDF", "PWF", "OSF", "RNF"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "ai4i2020.csv"

    request = urllib.request.Request(SOURCE_URL,
                                     headers={"User-Agent": "machine-failure-risk-portfolio/1.0"})

    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read(5_000_001)

    if len(archive_bytes) > 5_000_000:
        raise ValueError("Download exceeds the expected size limit.")

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        matches = [name for name in archive.namelist()
                   if Path(name).name == "ai4i2020.csv"]

        if len(matches) != 1:
            raise ValueError("Expected exactly one ai4i2020.csv file.")

        if archive.getinfo(matches[0]).file_size > 5_000_000:
            raise ValueError("CSV exceeds the expected size limit.")

        csv_bytes = archive.read(matches[0])

    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig")))

    if reader.fieldnames != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected CSV columns: {reader.fieldnames}")

    rows = list(reader)

    if len(rows) != 10_000:
        raise ValueError(f"Expected 10,000 rows; received {len(rows)}.")

    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV contains malformed rows.")

    digest = hashlib.sha256(csv_bytes).hexdigest()

    if output_path.exists():
        existing_digest = hashlib.sha256(output_path.read_bytes()).hexdigest()

        if existing_digest != digest:
            raise ValueError("Downloaded data differs from the existing file. "
                             "Existing data was preserved.")
    else:
        temporary_path = output_path.with_suffix(".csv.tmp")
        temporary_path.write_bytes(csv_bytes)
        temporary_path.replace(output_path)

    manifest = {"dataset": "AI4I 2020 Predictive Maintenance",
                "source_url": SOURCE_URL,
                "doi": "10.24432/C5HS5C",
                "license": "CC BY 4.0",
                "synthetic": True,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "filename": output_path.name,
                "sha256": digest,
                "rows": len(rows),
                "columns": EXPECTED_COLUMNS}

    manifest_path = OUTPUT_DIR / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n",
                                  encoding="utf-8")
    temporary_manifest.replace(manifest_path)

    print(f"READY: {output_path}")
    print(f"PASS: {len(rows):,} rows, {len(EXPECTED_COLUMNS)} columns")
    print(f"SHA256: {digest}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
