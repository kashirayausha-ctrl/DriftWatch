from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from driftwatch.data_ingestion import (
    compare_numeric_features,
    load_csv,
    split_reference_current,
    validate_dataset_pair,
)
from driftwatch.detectors import calculate_psi, ks_test, adwin_test
from driftwatch.simulation import make_dataset, inject_drift, evaluate_model

st.set_page_config(page_title="DriftWatch", page_icon="📡", layout="wide")
st.title("📡 DriftWatch")
st.caption("Monitor changing data distributions and understand their impact on model performance.")

st.header("Upload and compare CSV datasets")
upload_mode = st.radio(
    "How would you like to provide data?",
    ["Upload reference and current CSV files", "Upload one CSV and split it automatically"],
    horizontal=True,
    key="csv_upload_mode",
)
reference_fraction = 0.7
if upload_mode == "Upload one CSV and split it automatically":
    reference_fraction = st.slider(
        "Reference portion (%)", min_value=20, max_value=80, value=70, step=5,
        help="The first portion of rows is the reference baseline; the remaining rows are current data.",
    ) / 100.0

with st.form("csv_drift_upload_form"):
    if upload_mode == "Upload reference and current CSV files":
        reference_file = st.file_uploader("Reference dataset (.csv)", type=["csv"], key="reference_csv")
        current_file = st.file_uploader("Current dataset (.csv)", type=["csv"], key="current_csv")
        single_file = None
    else:
        single_file = st.file_uploader("Dataset to split (.csv)", type=["csv"], key="single_csv")
        reference_file = current_file = None
    analyze_upload = st.form_submit_button("Analyze uploaded data", type="primary")

if analyze_upload:
    # Invalidate previous results before processing a new submission.
    # If validation or analysis fails, stale results must not remain visible.
    st.session_state.pop("csv_analysis", None)
    try:
        with st.spinner("Validating CSV data and calculating drift metrics..."):
            if upload_mode == "Upload reference and current CSV files":
                if reference_file is None or current_file is None:
                    raise ValueError("Please upload both the reference and current CSV files.")
                reference_frame = load_csv(reference_file)
                current_frame = load_csv(current_file)
            else:
                if single_file is None:
                    raise ValueError("Please upload a CSV file.")
                combined_frame = load_csv(single_file)
                reference_frame, current_frame = split_reference_current(
                    combined_frame, reference_fraction=reference_fraction
                )
            reference_frame, current_frame, numeric_features = validate_dataset_pair(
                reference_frame, current_frame
            )
            report = compare_numeric_features(reference_frame, current_frame, numeric_features)
            st.session_state["csv_analysis"] = {
                "reference": reference_frame,
                "current": current_frame,
                "report": report,
                "mode": upload_mode,
            }
    except (TypeError, ValueError) as exc:
        st.error(str(exc))

if "csv_analysis" in st.session_state:
    uploaded = st.session_state["csv_analysis"]
    reference_frame = uploaded["reference"]
    current_frame = uploaded["current"]
    report = uploaded["report"]
    st.subheader("CSV analysis results")
    st.caption(uploaded["mode"])
    missing_columns = ["Reference missing", "Current missing"]
    if report[missing_columns].to_numpy().sum() > 0:
        st.warning(
            "Missing values were found. Drift metrics use finite numeric values only; "
            "missing and non-finite values are excluded from the calculations."
        )
        missing_summary = report[
            ["Feature", "Reference missing", "Current missing",
             "Reference finite n", "Current finite n"]
        ]
        st.dataframe(missing_summary, use_container_width=True, hide_index=True)
    else:
        st.success("No missing values found in the analyzed numeric features.")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Reference rows", f"{len(reference_frame):,}")
    metric2.metric("Current rows", f"{len(current_frame):,}")
    metric3.metric("Features analyzed", f"{len(report):,}")
    st.dataframe(report, use_container_width=True, hide_index=True)
    selected_feature = st.selectbox(
        "Inspect feature distribution", report["Feature"].tolist(), key="uploaded_feature"
    )
    distribution = pd.DataFrame({
        "Value": pd.concat(
            [reference_frame[selected_feature], current_frame[selected_feature]],
            ignore_index=True,
        ),
        "Dataset": (
            ["Reference"] * len(reference_frame) + ["Current"] * len(current_frame)
        ),
    })
    st.plotly_chart(
        px.histogram(
            distribution, x="Value", color="Dataset", barmode="overlay",
            histnorm="probability density", opacity=0.55,
            title=f"Uploaded data: {selected_feature}",
        ),
        use_container_width=True,
    )
    st.download_button(
        "Download drift report (CSV)",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="driftwatch_csv_drift_report.csv",
        mime="text/csv",
    )

st.divider()
st.header("Synthetic drift experiment")
with st.sidebar:
    st.header("Experiment settings")
    n_samples = st.slider("Number of samples", 500, 10000, 3000, step=500)
    drift_type = st.selectbox("Drift scenario", ["No drift", "Feature drift", "Covariate drift", "Concept drift"])
    drift_strength = st.slider("Drift strength", 0.1, 3.0, 1.0, 0.1)
    drift_start = st.slider("Drift starts at (%)", 40, 90, 65, 5)
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42)

if st.button("Run drift experiment", type="secondary"):
    with st.spinner("Generating data and running detectors..."):
        X, y = make_dataset(n_samples=int(n_samples), random_state=int(random_state))
        split = int(len(X) * drift_start / 100)
        X_changed, y_changed = inject_drift(
            X, y, start=split, drift_type=drift_type, strength=float(drift_strength),
            random_state=int(random_state)
        )
        results = evaluate_model(X_changed, y_changed, split)
        st.session_state["experiment"] = {
            "X": X_changed, "y": y_changed, "split": split, "results": results,
            "drift_type": drift_type, "drift_strength": drift_strength
        }

if "experiment" not in st.session_state:
    st.info("Upload CSV data above, or configure a synthetic experiment in the sidebar.")
    st.stop()

exp = st.session_state["experiment"]
X, y, split, results = exp["X"], exp["y"], exp["split"], exp["results"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Scenario", exp["drift_type"])
m2.metric("Drift starts", f"{split:,} samples")
m3.metric("Accuracy before", f"{results['accuracy_before']:.3f}")
m4.metric("Accuracy after", f"{results['accuracy_after']:.3f}",
          delta=f"{results['accuracy_after'] - results['accuracy_before']:+.3f}")

st.subheader("1. Data distribution")
feature = st.selectbox("Feature to inspect", list(X.columns))
plot_df = pd.DataFrame({
    feature: X[feature],
    "Period": np.where(np.arange(len(X)) < split, "Reference", "Current")
})
fig = px.histogram(plot_df, x=feature, color="Period", barmode="overlay",
                   histnorm="probability density", opacity=0.55,
                   title=f"Reference vs current distribution: {feature}")
st.plotly_chart(fig, use_container_width=True)

st.subheader("2. Drift detection results")
reference = X.iloc[:split][feature].to_numpy()
current = X.iloc[split:][feature].to_numpy()
psi = calculate_psi(reference, current)
ks_stat, ks_p, ks_drift = ks_test(reference, current)
adwin = adwin_test(np.r_[reference, current], split)

detector_df = pd.DataFrame([
    {"Detector": "PSI", "Score": psi, "Decision": "Drift" if psi >= 0.2 else ("Possible drift" if psi >= 0.1 else "No drift"),
     "Interpretation": "PSI < 0.1: stable; 0.1–0.2: moderate; ≥ 0.2: significant"},
    {"Detector": "KS test", "Score": ks_stat, "Decision": "Drift" if ks_drift else "No drift",
     "Interpretation": f"p-value = {ks_p:.4g}; significance level = 0.05"},
    {"Detector": "ADWIN", "Score": adwin["score"], "Decision": adwin["decision"],
     "Interpretation": adwin["details"]},
])
st.dataframe(detector_df, use_container_width=True, hide_index=True)

c1, c2 = st.columns(2)
with c1:
    st.metric("PSI", f"{psi:.4f}")
    st.caption("Population Stability Index. Thresholds are practical heuristics, not universal guarantees.")
with c2:
    st.metric("KS p-value", f"{ks_p:.4g}")
    st.caption("A small p-value indicates evidence that the two samples differ.")

st.subheader("3. Model performance")
perf_df = pd.DataFrame({
    "Period": ["Before drift", "After drift"],
    "Accuracy": [results["accuracy_before"], results["accuracy_after"]],
    "F1 score": [results["f1_before"], results["f1_after"]],
})
st.plotly_chart(px.bar(perf_df.melt("Period", var_name="Metric", value_name="Score"),
                       x="Metric", y="Score", color="Period", barmode="group",
                       range_y=[0, 1], title="Predictive performance comparison"),
                use_container_width=True)
st.dataframe(perf_df, use_container_width=True, hide_index=True)

st.subheader("4. Experiment notes")
st.write(
    "The reference period is used as the baseline distribution. The current period is compared "
    "against it. A drift alert indicates a distributional change; it does not automatically prove "
    "that model quality has degraded. Confirm impact using labelled outcomes and performance metrics."
)
