# EquiVault

EquiVault is a privacy-fairness audit sandbox for tabular AI systems. It helps teams explore the privacy-fairness paradox by applying multiple anonymization strategies to the same dataset, training comparison models, and recommending the technique that best balances privacy, utility, and bias reduction.

## What it does

- Upload a sensitive CSV dataset through a web dashboard
- Select the target column, protected attribute, quasi-identifiers, and optional sensitive column
- Generate four privacy variants in parallel:
  - `k-anonymity`
  - `l-diversity`
  - `t-closeness`
  - `differential-privacy` style noise injection
- Train a baseline model on the raw data and compare anonymized variants on the same untouched test split
- Measure:
  - model utility with weighted F1 and accuracy
  - fairness with disparate impact, equal opportunity gap, and error rate gap
  - privacy with technique-aware heuristic scoring
- Produce a recommendation card ranking the least harmful anonymization strategy for the dataset

## Architecture

```text
CSV Upload
  -> Data Profiling
  -> Parallel Anonymization Variants
  -> Baseline + Variant Model Training
  -> Raw Test-Set Inference
  -> Utility / Fairness / Privacy Scoring
  -> Recommendation Dashboard
```

## Run locally

```bash
pip install -e .[dev]
uvicorn equivault.api:app --reload
```

Open `http://127.0.0.1:8000`.

## CLI usage

```bash
equivault dataset.csv --target-column loan_default --protected-column gender --quasi-identifiers age,zip_code --sensitive-column income_band
```

## Testing

```bash
pytest
```

## Google Solution Challenge pitch framing

EquiVault is designed around a simple story: aggressive privacy preservation can erase minority signal and quietly create biased models. The platform makes that tradeoff visible by testing privacy strategies side by side and showing which option preserves compliance without disproportionately harming protected groups.
