# EquiVault

EquiVault is a privacy-fairness audit sandbox for tabular AI systems. It helps developers, students, and hackathon teams test the privacy-fairness paradox on real CSV datasets by applying multiple anonymization strategies, training comparison models, and recommending the technique that best balances privacy, utility, and bias.

## Why this exists

Privacy protections and fair AI outcomes can conflict.

When a dataset is aggressively anonymized, minority-group signal is often the first thing to disappear. That can produce models that look acceptable on overall accuracy while quietly degrading performance for underrepresented groups.

EquiVault makes that tradeoff visible.

You upload a CSV, choose the target column, protected attribute, and quasi-identifiers, and the app:

- profiles the raw dataset
- generates multiple privacy-preserving variants
- trains a baseline model and comparison models
- evaluates utility and fairness on the same raw test split
- ranks the privacy strategy that causes the least harmful tradeoff

## Features

- FastAPI backend with a lightweight web dashboard
- CSV-based workflow for tabular datasets
- Parallel anonymization experiments for:
  - `k-anonymity`
  - `l-diversity`
  - `t-closeness`
  - differential-privacy style noise injection
- Baseline vs masked-model comparison
- Utility metrics:
  - weighted F1 score
  - accuracy
- Fairness metrics:
  - disparate impact ratio
  - equal opportunity gap
  - error rate gap
- Recommendation score combining privacy, utility, and fairness
- CLI entrypoint for running audits without the UI
- Automated tests for API, engine logic, and frontend contract checks

## Architecture

```text
CSV Upload
  -> Data Profiling
  -> Parallel Anonymization Variants
  -> Baseline Model Training
  -> Variant Model Training
  -> Raw Test-Set Inference
  -> Utility / Fairness / Privacy Scoring
  -> Ranked Recommendation Dashboard
```

## Tech stack

- Python 3.11+
- FastAPI
- Pandas
- NumPy
- scikit-learn
- Uvicorn
- Plain HTML, CSS, and JavaScript frontend

## Project structure

```text
src/equivault/
  api.py
  cli.py
  engine.py
  models.py
  static/
    index.html
    app.js
    styles.css

tests/
  fixtures/
  test_api.py
  test_engine.py
  test_frontend.py
```

## Requirements

- Python 3.11 or newer
- `pip`

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Shubhamxgit/EquiValut.git
cd EquiValut
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -e .[dev]
```

## Run the app

Start the local server:

```bash
uvicorn equivault.api:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

## How to use the web app

### 1. Prepare a CSV dataset

Your CSV should include:

- a target column
- a protected attribute column
- one or more quasi-identifier columns
- an optional sensitive column

Example:

```csv
age,zip_code,gender,income_band,loan_default
24,10001,F,low,1
26,10002,F,low,1
32,10004,M,mid,0
34,10005,M,mid,0
41,10007,F,high,1
43,10008,M,high,0
```

### 2. Fill in the form

- `Dataset`: upload your CSV file
- `Target column`: the label the model should predict
- `Protected column`: the demographic attribute to audit for bias
- `Quasi-identifiers`: comma-separated identifying columns
- `Sensitive column`: optional private field used in privacy transforms
- `k`, `l`, `t threshold`, `epsilon`: privacy strategy parameters

### 3. Run the audit

The dashboard will return:

- dataset profile
- minority group distribution
- four technique cards
- per-technique privacy, utility, and fairness scores
- a recommendation summary

## CLI usage

You can also run an audit from the terminal:

```bash
equivault dataset.csv --target-column loan_default --protected-column gender --quasi-identifiers age,zip_code --sensitive-column income_band
```

This prints the full JSON report to stdout.

## API

### `GET /`

Returns the web dashboard.

### `GET /health`

Returns:

```json
{"status":"ok"}
```

### `POST /api/audit`

Multipart form fields:

- `file`: CSV file
- `target_column`: required
- `protected_column`: required
- `quasi_identifiers`: required, comma-separated
- `sensitive_column`: optional
- `k_value`: optional, default `5`
- `l_value`: optional, default `3`
- `t_threshold`: optional, default `0.2`
- `epsilon`: optional, default `1.0`
- `utility_weight`: optional, default `0.4`
- `fairness_weight`: optional, default `0.35`
- `privacy_weight`: optional, default `0.25`

Example response shape:

```json
{
  "config": {},
  "profile": {},
  "baseline": {},
  "techniques": [],
  "recommendation": {
    "optimal_technique": "l-diversity",
    "summary": "..."
  }
}
```

## Testing

Run the full test suite:

```bash
pytest
```

Current coverage includes:

- API happy paths
- invalid input handling
- small dataset edge cases
- single-class target handling
- missing protected or sensitive values
- multi-group protected attributes
- frontend asset and contract checks

## Known limitations

This project is a practical prototype, not a formal privacy guarantee system.

- The privacy transforms are heuristic approximations designed for demonstration and comparison.
- The differential privacy step is a DP-style noise injection, not a full production-grade DP accounting pipeline.
- The current model is a lightweight scikit-learn baseline, not a domain-tuned enterprise model.
- The recommendation score is a weighted heuristic and should support human review.

For a research-grade or production deployment, you would likely replace parts of the engine with libraries such as:

- TensorFlow Privacy
- ARX
- Fairlearn
- a stronger model training pipeline
- persistent storage and job orchestration

## Troubleshooting

### The app says the CSV is empty

Make sure the uploaded file is a real CSV with headers and at least a few data rows.

### The app says required columns are missing

Check the exact spelling and capitalization of your selected field names.

### Small datasets fail validation

The app requires a minimum number of usable rows for meaningful train/test evaluation.

### Pytest creates local cache warnings on Windows

That is a local environment issue and does not indicate an application failure.

## Demo pitch framing

EquiVault is designed for the "Unbiased AI Decision" theme:

> privacy can protect people, but if applied carelessly it can also erase minority signal and create unfair models

The product pitch is simple:

Instead of forcing a data scientist to guess which privacy method is safest, EquiVault tests the major options automatically and recommends the one that preserves compliance without disproportionately harming protected groups.

## License

No license file has been added yet. If you want this project to be reusable by others on GitHub, add a license such as MIT.
