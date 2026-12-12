from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from driftwatch.data_ingestion import (
    compare_numeric_features,
    load_csv,
    split_reference_current,
    validate_dataset_pair,
)
from driftwatch.detectors import calculate_psi, ks_test, adwin_test
from driftwatch.simulation import make_dataset, inject_drift, evaluate_model


# ---------------------------------------------------------------------------
# Page configuration and visual system
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DriftWatch | Data Monitoring",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --dw-ink: #172b4d;
        --dw-muted: #64748b;
        --dw-blue: #2563eb;
        --dw-blue-soft: #eff6ff;
        --dw-border: #e2e8f0;
        --dw-surface: #ffffff;
        --dw-canvas: #f6f8fc;
      }
      .stApp { background: var(--dw-canvas); color: var(--dw-ink); }
      [data-testid="stHeader"] { background: rgba(246,248,252,.92); }
      [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--dw-border);
      }
      [data-testid="stSidebar"] > div { padding-top: 1.25rem; }
      .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
      h1, h2, h3 { color: var(--dw-ink); letter-spacing: -0.025em; }
      h1 { font-weight: 750; }
      h2 { font-weight: 700; margin-top: .35rem; }
      p, label, [data-testid="stCaptionContainer"] { color: var(--dw-muted); }
      [data-testid="stMetric"] {
        background: var(--dw-surface);
        border: 1px solid var(--dw-border);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15,23,42,.035);
      }
      [data-testid="stMetricLabel"] p { color: var(--dw-muted); font-weight: 600; }
      [data-testid="stMetricValue"] { color: var(--dw-ink); font-weight: 750; }
      [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--dw-border);
        border-radius: 14px;
        background: var(--dw-surface);
      }
      .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
        border-radius: 9px;
        min-height: 2.55rem;
        font-weight: 650;
        border: 1px solid #cbd5e1;
        transition: all .15s ease;
      }
      .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {
        background: var(--dw-blue);
        border-color: var(--dw-blue);
        color: white;
      }
      .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--dw-blue);
        color: var(--dw-blue);
      }
      [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--dw-border);
        border-radius: 10px;
        overflow: hidden;
      }
      [data-baseweb="input"] input, [data-baseweb="select"] > div,
      [data-testid="stFileUploader"] section {
        border-radius: 9px;
      }
      [data-testid="stFileUploader"] section {
        background: #fbfdff;
        border: 1px dashed #b8c7dc;
      }
      [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid var(--dw-border);
      }
      [data-testid="stTabs"] button[role="tab"] {
        border-radius: 9px 9px 0 0;
        padding: 12px 18px;
        font-weight: 650;
      }
      .dw-brand {
        display:flex; align-items:center; gap:12px; margin-bottom:8px;
      }
      .dw-mark {
        display:flex; align-items:center; justify-content:center;
        width:44px; height:44px; border-radius:13px;
        background:var(--dw-blue-soft); color:var(--dw-blue);
        font-size:23px; font-weight:800;
      }
      .dw-brand-name { font-size:1.65rem; font-weight:800; color:var(--dw-ink); letter-spacing:-.04em; }
      .dw-subtitle { color:var(--dw-muted); margin:0 0 1.5rem 56px; font-size:.94rem; }
      .dw-eyebrow { color:var(--dw-blue); text-transform:uppercase; letter-spacing:.11em; font-size:.72rem; font-weight:800; }
      .dw-panel-title { color:var(--dw-ink); font-size:1.08rem; font-weight:750; margin-bottom:.2rem; }
      .dw-panel-copy { color:var(--dw-muted); font-size:.9rem; }
      .dw-sidebar-brand { padding: 4px 8px 18px; border-bottom:1px solid var(--dw-border); margin-bottom:18px; }
      .dw-sidebar-brand strong { display:block; color:var(--dw-ink); font-size:1.2rem; }
      .dw-sidebar-brand span { color:var(--dw-muted); font-size:.78rem; }
      div[data-testid="stAlert"] { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar identity and synthetic experiment controls
with st.sidebar:
    st.markdown(
        '<div class="dw-sidebar-brand"><strong>📡 DriftWatch</strong>'
        '<span>Data observability workspace</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Synthetic experiment settings")
    n_samples = st.slider("Number of samples", 500, 10000, 3000, step=500)
    drift_type = st.selectbox(
        "Drift scenario",
        ["No drift", "Feature drift", "Covariate drift", "Concept drift"],
    )
    drift_strength = st.slider("Drift strength", 0.1, 3.0, 1.0, 0.1)
    drift_start = st.slider("Drift starts at (%)", 40, 90, 65, 5)
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    st.markdown("---")
    st.caption("DriftWatch · Data monitoring and experimentation")


# Main application header
st.markdown(
    '<div class="dw-brand"><div class="dw-mark">D</div>'
    '<div class="dw-brand-name">DriftWatch</div></div>'
    '<div class="dw-subtitle">Understand data changes before they affect your models.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="dw-eyebrow">Monitoring workspace</div>',
    unsafe_allow_html=True,
)
overview_tab, csv_tab, experiment_tab = st.tabs(
    ["Overview", "CSV monitoring", "Synthetic lab"]
)


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with overview_tab:
    st.header("Workspace overview")
    st.caption("A single place to compare datasets and run controlled drift experiments.")

    csv_state = st.session_state.get("csv_analysis")
    experiment_state = st.session_state.get("experiment")
    csv_features = len(csv_state["report"]) if csv_state else 0
    csv_drift_count = (
        int(csv_state["report"]["Decision"].astype(str).str.contains("Drift", case=False).sum())
        if csv_state is not None and "Decision" in csv_state["report"]
        else 0
    )

    top1, top2, top3 = st.columns(3)
    top1.metric("CSV analysis", "Ready" if csv_state else "Not run")
    top2.metric("Features analyzed", f"{csv_features:,}")
    top3.metric("Features flagged", f"{csv_drift_count:,}")

    st.markdown("### Get started")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**01 · Compare your data**")
            st.markdown(
                "Upload a reference baseline and a current CSV, or split one "
                "chronologically ordered file into two comparison windows."
            )
            st.caption("PSI · KS · Wasserstein · Jensen–Shannon")
    with right:
        with st.container(border=True):
            st.markdown("**02 · Run a controlled experiment**")
            st.markdown(
                "Generate synthetic data, inject a selected drift scenario, "
                "and compare detector signals and model performance."
            )
            st.caption("Simulation · Detectors · Model evaluation")

    if csv_state:
        st.markdown("### Latest CSV analysis")
        st.caption(csv_state["mode"])
        st.dataframe(csv_state["report"], use_container_width=True, hide_index=True)
    if experiment_state:
        st.markdown("### Latest synthetic experiment")
        exp_results = experiment_state["results"]
        a, b, c = st.columns(3)
        a.metric("Scenario", experiment_state["drift_type"])
        b.metric("Accuracy before", f"{exp_results['accuracy_before']:.3f}")
        c.metric(
            "Accuracy after",
            f"{exp_results['accuracy_after']:.3f}",
            delta=f"{exp_results['accuracy_after'] - exp_results['accuracy_before']:+.3f}",
        )
    if not csv_state and not experiment_state:
        st.info("No analyses yet. Start with CSV monitoring or run a synthetic experiment.")


# ---------------------------------------------------------------------------
# CSV monitoring
# ---------------------------------------------------------------------------
with csv_tab:
    st.header("Upload and compare datasets")
    st.caption("Validate two datasets and measure feature-level distribution changes.")

    upload_mode = st.radio(
        "Data input method",
        [
            "Upload reference and current CSV files",
            "Upload one CSV and split it automatically",
        ],
        horizontal=True,
        key="csv_upload_mode",
    )
    reference_fraction = 0.7
    if upload_mode == "Upload one CSV and split it automatically":
        reference_fraction = st.slider(
            "Reference portion (%)",
            min_value=20,
            max_value=80,
            value=70,
            step=5,
            help="The first portion of rows is the reference baseline; the remaining rows are current data.",
        ) / 100.0

    with st.container(border=True):
        st.markdown("**Dataset files**")
        with st.form("csv_drift_upload_form", clear_on_submit=False):
            if upload_mode == "Upload reference and current CSV files":
                file_col1, file_col2 = st.columns(2)
                with file_col1:
                    reference_file = st.file_uploader(
                        "Reference dataset (.csv)", type=["csv"], key="reference_csv"
                    )
                with file_col2:
                    current_file = st.file_uploader(
                        "Current dataset (.csv)", type=["csv"], key="current_csv"
                    )
                single_file = None
            else:
                single_file = st.file_uploader(
                    "Dataset to split (.csv)", type=["csv"], key="single_csv"
                )
                reference_file = current_file = None
            analyze_upload = st.form_submit_button(
                "Analyze uploaded data", type="primary", use_container_width=True
            )

    if analyze_upload:
        # Clear old results before processing a new submission so invalid uploads
        # cannot leave stale metrics or charts on screen.
        st.session_state.pop("csv_analysis", None)
        try:
            with st.spinner("Validating datasets and calculating drift metrics..."):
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
                report = compare_numeric_features(
                    reference_frame, current_frame, numeric_features
                )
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

        st.markdown("### Analysis summary")
        missing_columns = ["Reference missing", "Current missing"]
        if report[missing_columns].to_numpy().sum() > 0:
            st.warning(
                "Missing values were found. Drift metrics use finite numeric values only; "
                "missing and non-finite values are excluded from the calculations."
            )
            missing_summary = report[
                [
                    "Feature",
                    "Reference missing",
                    "Current missing",
                    "Reference finite n",
                    "Current finite n",
                ]
            ]
            st.dataframe(missing_summary, use_container_width=True, hide_index=True)
        else:
            st.success("No missing values found in the analyzed numeric features.")

        k1, k2, k3 = st.columns(3)
        k1.metric("Reference rows", f"{len(reference_frame):,}")
        k2.metric("Current rows", f"{len(current_frame):,}")
        k3.metric("Features analyzed", f"{len(report):,}")

        st.markdown("### Feature-level drift results")
        st.dataframe(report, use_container_width=True, hide_index=True)

        st.markdown("### Feature distribution")
        selected_feature = st.selectbox(
            "Select a feature",
            report["Feature"].tolist(),
            key="uploaded_feature",
        )
        distribution = pd.DataFrame(
            {
                "Value": pd.concat(
                    [
                        reference_frame[selected_feature],
                        current_frame[selected_feature],
                    ],
                    ignore_index=True,
                ),
                "Dataset": (
                    ["Reference"] * len(reference_frame)
                    + ["Current"] * len(current_frame)
                ),
            }
        )
        fig = px.histogram(
            distribution,
            x="Value",
            color="Dataset",
            barmode="overlay",
            histnorm="probability density",
            opacity=0.55,
            color_discrete_map={"Reference": "#2563eb", "Current": "#f59e0b"},
            title=f"Reference vs current · {selected_feature}",
        )
        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#334155",
            legend_title_text="Dataset",
            margin=dict(l=12, r=12, t=55, b=12),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            "Download drift report (CSV)",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="driftwatch_csv_drift_report.csv",
            mime="text/csv",
        )
    else:
        st.info("Upload your CSV dataset(s) above to generate a feature-level drift report.")


# ---------------------------------------------------------------------------
# Synthetic experiment lab
# ---------------------------------------------------------------------------
with experiment_tab:
    st.header("Synthetic drift experiment")
    st.caption("Generate controlled distribution changes and evaluate detector and model behaviour.")

    if st.button("Run drift experiment", type="primary"):
        with st.spinner("Generating data and running detectors..."):
            X, y = make_dataset(
                n_samples=int(n_samples), random_state=int(random_state)
            )
            split = int(len(X) * drift_start / 100)
            X_changed, y_changed = inject_drift(
                X,
                y,
                start=split,
                drift_type=drift_type,
                strength=float(drift_strength),
                random_state=int(random_state),
            )
            results = evaluate_model(X_changed, y_changed, split)
            st.session_state["experiment"] = {
                "X": X_changed,
                "y": y_changed,
                "split": split,
                "results": results,
                "drift_type": drift_type,
                "drift_strength": drift_strength,
            }

    if "experiment" not in st.session_state:
        st.info("Configure the experiment in the sidebar, then select Run drift experiment.")
    else:
        exp = st.session_state["experiment"]
        X, y, split, results = (
            exp["X"],
            exp["y"],
            exp["split"],
            exp["results"],
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Scenario", exp["drift_type"])
        m2.metric("Drift starts", f"{split:,} samples")
        m3.metric("Accuracy before", f"{results['accuracy_before']:.3f}")
        m4.metric(
            "Accuracy after",
            f"{results['accuracy_after']:.3f}",
            delta=f"{results['accuracy_after'] - results['accuracy_before']:+.3f}",
        )

        st.markdown("### 01 · Data distribution")
        feature = st.selectbox("Feature to inspect", list(X.columns), key="synthetic_feature")
        plot_df = pd.DataFrame(
            {
                feature: X[feature],
                "Period": np.where(
                    np.arange(len(X)) < split, "Reference", "Current"
                ),
            }
        )
        fig = px.histogram(
            plot_df,
            x=feature,
            color="Period",
            barmode="overlay",
            histnorm="probability density",
            opacity=0.55,
            color_discrete_map={"Reference": "#2563eb", "Current": "#f59e0b"},
            title=f"Reference vs current distribution · {feature}",
        )
        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#334155",
            margin=dict(l=12, r=12, t=55, b=12),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 02 · Drift detection")
        reference_values = X.iloc[:split][feature].to_numpy()
        current_values = X.iloc[split:][feature].to_numpy()
        psi = calculate_psi(reference_values, current_values)
        ks_stat, ks_p, ks_drift = ks_test(reference_values, current_values)
        adwin = adwin_test(np.r_[reference_values, current_values], split)

        detector_df = pd.DataFrame(
            [
                {
                    "Detector": "PSI",
                    "Score": psi,
                    "Decision": (
                        "Drift" if psi >= 0.2
                        else ("Possible drift" if psi >= 0.1 else "No drift")
                    ),
                    "Interpretation": "PSI < 0.1: stable; 0.1–0.2: moderate; ≥ 0.2: significant",
                },
                {
                    "Detector": "KS test",
                    "Score": ks_stat,
                    "Decision": "Drift" if ks_drift else "No drift",
                    "Interpretation": f"p-value = {ks_p:.4g}; significance level = 0.05",
                },
                {
                    "Detector": "ADWIN",
                    "Score": adwin["score"],
                    "Decision": adwin["decision"],
                    "Interpretation": adwin["details"],
                },
            ]
        )
        st.dataframe(detector_df, use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        d1.metric("PSI", f"{psi:.4f}")
        d1.caption("Population Stability Index. Thresholds are practical heuristics, not universal guarantees.")
        d2.metric("KS p-value", f"{ks_p:.4g}")
        d2.caption("A small p-value indicates evidence that the two samples differ.")

        st.markdown("### 03 · Model performance")
        perf_df = pd.DataFrame(
            {
                "Period": ["Before drift", "After drift"],
                "Accuracy": [results["accuracy_before"], results["accuracy_after"]],
                "F1 score": [results["f1_before"], results["f1_after"]],
            }
        )
        perf_fig = px.bar(
            perf_df.melt("Period", var_name="Metric", value_name="Score"),
            x="Metric",
            y="Score",
            color="Period",
            barmode="group",
            range_y=[0, 1],
            color_discrete_map={"Before drift": "#2563eb", "After drift": "#f59e0b"},
            title="Predictive performance comparison",
        )
        perf_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#334155",
            margin=dict(l=12, r=12, t=55, b=12),
        )
        st.plotly_chart(perf_fig, use_container_width=True)
        st.dataframe(perf_df, use_container_width=True, hide_index=True)

        with st.expander("Experiment interpretation"):
            st.write(
                "The reference period is used as the baseline distribution. The current period "
                "is compared against it. A drift alert indicates a distributional change; it "
                "does not automatically prove that model quality has degraded. Confirm impact "
                "using labelled outcomes and performance metrics."
            )
