# Machine Failure Risk

[Live demo](https://saniya-machine-failure-risk.streamlit.app)

Machine failure classification using the public, synthetic AI4I 2020
Predictive Maintenance dataset. Includes a reproducible training pipeline,
a frozen alert policy, a FastAPI service, a Streamlit interface, prediction
logging, and a simulated feature-drift demonstration.

The model classifies supplied measurements. It does not predict remaining
useful life or time until failure.

## Features

- Dataset download, source hashing, and validation.
- Separate training, validation, and test partitions.
- Dummy, logistic regression, and Random Forest baselines.
- A sigmoid calibration experiment evaluated on validation data.
- Validation-based alert threshold selection.
- Frozen-model evaluation on the reserved test partition.
- Validated command-line and REST API predictions.
- Streamlit interface with downloadable prediction JSON.
- Rotating JSONL prediction logs.
- Training-reference feature distribution comparisons.
- Automated inference and API tests.

## Dataset

Source: [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

DOI: https://doi.org/10.24432/C5HS5C

Dataset license: CC BY 4.0.

The dataset contains 10,000 synthetic records. The target is `Machine failure`.

Model inputs:

- Product type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Record identifiers and failure-mode flags are excluded from model inputs.

Validation identified 27 records where the overall failure label disagrees
with the combined failure-mode flags. Original labels were preserved:
9 failure-labelled records have no failure-mode flag, and 18 records have
a failure-mode flag without the overall failure label.

## Data partitions

Records are sorted by UDI and divided into contiguous partitions.

| Partition | Records | Failures | Failure rate |
|---|---:|---:|---:|
| Training | 6,000 | 255 | 4.25% |
| Validation | 2,000 | 45 | 2.25% |
| Test | 2,000 | 39 | 1.95% |

Checks confirm complete coverage, no record overlap, and no identical model
inputs crossing partitions.

UDI order is not established as real chronological order. This split does
not demonstrate generalization to unseen physical machines or industrial sites.

## Model and alert policy

The selected model is the Random Forest trained on 6,000 training records.

A separate sigmoid calibration experiment used 4,800 fitting records and
1,200 calibration records. On validation data, calibration increased the
Brier score from approximately 0.0178 to 0.0188 compared with the same
uncalibrated 4,800-record model. Calibration was therefore not adopted.

The deployed output is an **uncalibrated model score**, not an established
real-world failure probability.

The alert threshold was selected on validation data to minimize false alerts
while achieving at least 80% validation recall.

Frozen threshold: `0.27254762903565494`.

An alert is raised when the score is greater than or equal to this threshold.
The test partition was not used to select the model or threshold.

## Reserved test results

| Metric | Result |
|---|---:|
| Average precision | 0.6934 |
| ROC-AUC | 0.9545 |
| Brier score | 0.0118 |
| Precision | 0.389 |
| Recall | 0.718 |
| F1 | 0.505 |
| Detected failures | 28 |
| Missed failures | 11 |
| False alerts | 44 |
| Total alerts | 72 |

The validation recall target of 80% did not transfer to the test partition.
Test recall was 71.8%. The threshold was not adjusted using these results.

The test partition contains only 39 failures, which limits the precision of
performance estimates.

## Local setup

Use Python 3.12.

From the project root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
