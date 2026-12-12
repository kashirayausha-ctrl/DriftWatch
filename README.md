# DriftWatch

A Streamlit application for experimenting with machine-learning data drift and comparing user-provided datasets.

## Features
- Upload CSV files as separate reference and current datasets.
- Upload one chronological CSV and split it into an earlier reference baseline and a later current window.
- Validate UTF-8 CSV content, file size, headers, row counts, and matching dataset schemas.
- Feature-wise PSI, two-sample Kolmogorov–Smirnov, Wasserstein, and Jensen–Shannon metrics.
- Download a feature-level drift report as CSV.
- Synthetic binary-classification data generation and controlled no-drift, feature-drift, covariate-drift, and concept-drift scenarios.
- ADWIN change detection using River.
- Random Forest performance comparison before and after the synthetic change point.

## CSV upload workflow

1. Open **Upload and compare CSV datasets** in the dashboard.
2. Choose either two-file comparison or one-file automatic splitting.
3. For two-file comparison, upload a reference CSV and a current CSV. Both files must have the same column names; column order may differ.
4. For one-file comparison, upload a CSV whose rows are in chronological order. The first selected percentage becomes the reference dataset and the remaining rows become current data.
5. DriftWatch analyzes shared numeric columns. Non-numeric columns are retained in the uploaded data but are not passed to numeric distribution tests.
6. Review the feature-level metrics and download the CSV report.

The default upload limit is 50 MiB per file. CSV uploads are processed in memory and are not written to disk. Files must be UTF-8 encoded (a UTF-8 BOM is accepted). At least two rows per comparison window are required.

## Setup (Windows / VS Code)

Use Python 3.11–3.13 for the smoothest compatibility with scientific packages.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If `py -3.12` is not installed, use an installed compatible Python version:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed in the terminal, usually http://localhost:8501.

## Important research notes
- PSI thresholds (0.1 and 0.2) are common heuristics, not universal statistical rules.
- KS tests compare one-dimensional empirical distributions. Run feature-wise tests and consider multiple-testing correction for formal experiments.
- Wasserstein distance and Jensen–Shannon distance are distribution comparison measures; their magnitudes depend on feature scale or histogram configuration.
- A drift alert indicates a distributional change; it does not automatically prove that model quality has degraded. Confirm impact using labelled outcomes and performance metrics.
- The single-file split assumes rows are ordered in time. Randomly ordered data should not be interpreted as a chronological drift experiment.
- The uploaded-data workflow performs feature-distribution analysis. Model performance metrics require a labelled target and a separately designed evaluation procedure; they are not inferred from unlabeled CSVs.
