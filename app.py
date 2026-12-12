from __future__ import annotations

from pathlib import Path
import json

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
from driftwatch.event_store import DriftEventStore
from driftwatch.simulation import make_dataset, inject_drift, evaluate_model
from driftwatch.streaming import StreamingDriftMonitor


# =============================================================================
# Configuration and enterprise design system
# =============================================================================
st.set_page_config(
    page_title="DriftWatch | Observability",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

EVENT_DB_PATH = Path("data") / "driftwatch_events.db"
event_store = DriftEventStore(EVENT_DB_PATH)

st.markdown(
    """
    <style>
    :root {
      --dw-ink:#17243b; --dw-muted:#718096; --dw-blue:#315efb;
      --dw-blue-dark:#2449d8; --dw-blue-pale:#edf2ff; --dw-canvas:#f5f7fb;
      --dw-border:#e6eaf1; --dw-white:#fff; --dw-green:#16865b;
      --dw-amber:#b7791f; --dw-red:#d64550; --dw-sidebar:#101b31;
    }
    .stApp { background:var(--dw-canvas); color:var(--dw-ink); }
    [data-testid="stHeader"] { background:rgba(245,247,251,.92); }
    [data-testid="stSidebar"] { background:var(--dw-sidebar); border-right:1px solid #24324b; }
    [data-testid="stSidebar"] > div { padding:1.15rem .9rem 1.5rem; }
    [data-testid="stSidebar"] * { color:#d5deed; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#9eacc2; }
    [data-testid="stSidebar"] hr { border-color:#2b3952; }
    [data-testid="stSidebar"] label { color:#c7d2e3 !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
      padding:7px 10px; border-radius:8px; margin:2px 0; font-weight:600;
      color:#c7d2e3 !important; gap:9px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
      transform:scale(.78);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
      color:#fff !important; font-weight:750;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-testid="stNumberInput"] input {
      background:#fff !important; color:#17243b !important;
      border-color:#d7deea !important;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] svg,
    [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
      color:#334155 !important; fill:#334155 !important;
    }
    [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {
      color:#c7d2e3 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
      background:#243b66; color:#fff !important;
    }
    [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label { color:#c7d2e3 !important; }
    .block-container { max-width:1600px; padding:1.5rem 2.35rem 3.2rem; }
    h1,h2,h3,h4 { color:var(--dw-ink); letter-spacing:-.035em; }
    h1 { font-size:2.15rem; font-weight:820; margin-bottom:.15rem; }
    h2 { font-size:1.45rem; font-weight:760; }
    h3 { font-size:1.12rem; font-weight:740; }
    p, label, [data-testid="stCaptionContainer"] { color:var(--dw-muted); }
    [data-testid="stMetric"] {
      background:#fff; border:1px solid var(--dw-border); border-radius:14px;
      padding:17px 19px; box-shadow:0 5px 18px rgba(23,36,59,.035);
      min-height:112px;
    }
    [data-testid="stMetricLabel"] p { color:#75839a; font-size:.78rem; font-weight:700; }
    [data-testid="stMetricValue"] { color:var(--dw-ink); font-weight:820; }
    [data-testid="stVerticalBlockBorderWrapper"] {
      background:#fff; border:1px solid var(--dw-border); border-radius:15px;
      box-shadow:0 4px 16px rgba(23,36,59,.025);
    }
    .stButton > button, .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button {
      min-height:2.55rem; border-radius:9px; font-weight:680;
      border:1px solid #d7deea; transition:all .15s ease;
    }
    .stButton > button[kind="primary"],
    [data-testid="stFormSubmitButton"] button[kind="primary"] {
      background:var(--dw-blue); border-color:var(--dw-blue); color:#fff;
      box-shadow:0 4px 10px rgba(49,94,251,.18);
    }
    .stButton > button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
      background:var(--dw-blue-dark); border-color:var(--dw-blue-dark); color:#fff;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
      border-color:var(--dw-blue); color:var(--dw-blue);
    }
    [data-testid="stDataFrame"] { border:1px solid var(--dw-border); border-radius:10px; overflow:hidden; }
    [data-testid="stFileUploader"] section {
      background:#f9fbff; border:1px dashed #b8c7e3; border-radius:11px;
      padding:1rem .8rem;
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:7px; border-bottom:1px solid var(--dw-border); }
    [data-testid="stTabs"] button[role="tab"] { padding:11px 16px; font-weight:680; }
    div[data-testid="stAlert"] { border-radius:10px; border:1px solid var(--dw-border); }
    [data-testid="stSelectbox"] > div > div, [data-testid="stNumberInput"] input {
      border-radius:9px;
    }
    .dw-sidebar-brand {
      padding:8px 9px 22px; margin-bottom:20px;
      border-bottom:1px solid #2b3952;
    }
    .dw-logo {
      display:flex; align-items:center; justify-content:center; width:39px; height:39px;
      border-radius:12px; background:linear-gradient(145deg,#6687ff,#315efb);
      color:#fff !important; font-size:20px; font-weight:850; float:left; margin-right:11px;
      box-shadow:0 6px 16px rgba(49,94,251,.3);
    }
    .dw-sidebar-brand strong { display:block; color:#fff !important; font-size:1.13rem; letter-spacing:-.02em; }
    .dw-sidebar-brand span { color:#91a2bd !important; font-size:.73rem; }
    .dw-header {
      display:flex; align-items:center; justify-content:space-between;
      padding:0 0 17px; margin-bottom:23px; border-bottom:1px solid var(--dw-border);
    }
    .dw-header-brand { display:flex; align-items:center; gap:12px; }
    .dw-header-mark {
      width:43px; height:43px; display:flex; align-items:center; justify-content:center;
      border-radius:13px; background:linear-gradient(145deg,#6687ff,#315efb);
      color:#fff; font-size:22px; box-shadow:0 5px 14px rgba(49,94,251,.2);
    }
    .dw-header-title {
      display:block; font-size:1.55rem; line-height:1.1; font-weight:900;
      color:#14233d !important; -webkit-text-fill-color:#14233d !important;
      letter-spacing:-.045em; opacity:1 !important; text-shadow:none !important;
    }
    .dw-header-brand, .dw-header-brand div, .dw-header-brand span {
      opacity:1 !important; filter:none !important;
    }
    .dw-header-sub {
      display:block; color:#52627a !important; -webkit-text-fill-color:#52627a !important;
      opacity:1 !important; font-weight:500;
    }
    .dw-header-sub { color:var(--dw-muted); margin:5px 0 0; font-size:.82rem; }
    .dw-header-status {
      display:inline-flex; align-items:center; gap:7px; padding:7px 11px;
      border:1px solid #ccebdc; background:#effaf4; color:#16865b;
      border-radius:20px; font-size:.74rem; font-weight:750;
    }
    .dw-status-dot { width:7px; height:7px; background:#20a66b; border-radius:50%; }
    .dw-eyebrow { color:var(--dw-blue); font-size:.68rem; text-transform:uppercase; letter-spacing:.15em; font-weight:850; }
    .dw-muted { color:var(--dw-muted); }
    .dw-section-note { margin-top:-4px; margin-bottom:1.25rem; color:#78869b; font-size:.9rem; }
    .dw-panel-title { color:var(--dw-ink); font-size:1.02rem; font-weight:760; margin-bottom:.7rem; }
    [data-testid="stFileUploader"] small { color:#718096 !important; }
    [data-testid="stFileUploader"] button { color:#24324b !important; background:#fff !important; }
    [data-testid="stButton"] button:disabled { opacity:.58; color:#fff !important; }
    [data-testid="stNumberInput"] input { color:#17243b !important; }
    [data-testid="stSelectbox"] div[data-baseweb="select"] { color:#17243b !important; }
    [data-testid="stSelectbox"] div[data-baseweb="select"] * { color:inherit; }
    .dw-page-intro { max-width:900px; }
    @media (max-width: 900px) {
      .block-container { padding:1rem 1rem 2rem; }
      .dw-header-status { display:none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Shared helpers
# =============================================================================
def _decision_counts(frame: pd.DataFrame) -> tuple[int, int]:
    if frame.empty or "Decision" not in frame:
        return 0, 0
    decisions = frame["Decision"].astype(str).str.strip().str.casefold()
    # "No drift" contains the word "drift" too, so explicitly exclude it.
    flagged = decisions.str.contains("drift", na=False) & ~decisions.str.contains(
        "no drift", na=False
    )
    return int(flagged.sum()), int(len(frame))


def _severity_from_event(event: dict) -> str:
    psi = event.get("psi")
    if psi is None:
        return "medium"
    try:
        value = float(psi)
    except (TypeError, ValueError):
        return "medium"
    return "high" if value >= 0.2 else "medium"


def _event_frame(events: list[dict]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(
            columns=[
                "Storage ID", "Timestamp", "Feature", "Decision",
                "Severity", "Detectors", "PSI", "KS p-value",
            ]
        )
    rows = []
    for event in events:
        rows.append(
            {
                "Storage ID": event.get("storage_id"),
                "Timestamp": event.get("timestamp"),
                "Feature": event.get("feature"),
                "Decision": event.get("decision"),
                "Severity": event.get("severity", "—"),
                "Detectors": ", ".join(event.get("detectors", [])),
                "PSI": event.get("psi"),
                "KS p-value": event.get("ks_p_value"),
            }
        )
    return pd.DataFrame(rows)


def _plot_layout(fig):
    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font_color="#334155",
        margin=dict(l=12, r=12, t=55, b=12),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, linecolor="#e2e8f0")
    fig.update_yaxes(gridcolor="#edf2f7", zerolinecolor="#edf2f7")
    return fig


# =============================================================================
# Sidebar: navigation and experiment configuration
# =============================================================================
with st.sidebar:
    st.markdown(
        '<div class="dw-sidebar-brand"><div class="dw-logo">D</div>'
        '<strong>DriftWatch</strong><span>Enterprise data observability</span>'
        '<div style="clear:both"></div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "CSV monitoring",
            "Live monitoring",
            "Event history",
            "Synthetic lab",
        ],
        label_visibility="visible",
        key="dw_navigation",
    )
    st.markdown("---")
    st.caption("Monitoring workspace · CSV · Streaming · History")


# =============================================================================
# Header and global persisted state
# =============================================================================
st.markdown(
    '<div class="dw-header"><div class="dw-header-brand">'
    '<div class="dw-header-mark">⌁</div><div><div class="dw-header-title">DriftWatch</div>'
    '<div class="dw-header-sub">Data observability and model risk monitoring</div></div></div>'
    '<div class="dw-header-status"><span class="dw-status-dot"></span> Monitoring workspace</div></div>',
    unsafe_allow_html=True,
)
event_total = event_store.count()
header_left, header_right = st.columns([4, 1])
with header_left:
    st.markdown('<div class="dw-eyebrow">WORKSPACE / ' + page.upper() + '</div>', unsafe_allow_html=True)
with header_right:
    st.caption(f"●  {event_total:,} persisted events")


# =============================================================================
# Overview
# =============================================================================
if page == "Overview":
    st.title("Monitoring overview")
    st.caption("Operational snapshot of dataset analysis, live drift signals and experiment status.")

    csv_state = st.session_state.get("csv_analysis")
    experiment_state = st.session_state.get("experiment")
    recent_events = event_store.query(limit=5)
    csv_flagged, csv_total = _decision_counts(
        csv_state["report"] if csv_state else pd.DataFrame()
    )

    a, b, c, d = st.columns(4)
    a.metric("Persisted drift events", f"{event_total:,}")
    b.metric("CSV features analyzed", f"{len(csv_state['report']):,}" if csv_state else "—")
    c.metric("CSV features flagged", f"{csv_flagged:,}" if csv_state else "—")
    d.metric("Synthetic experiment", "Completed" if experiment_state else "Not run")

    st.markdown("### Operational status")
    left, right = st.columns([1.45, 1])
    with left:
        with st.container(border=True):
            st.markdown("**Recent drift events**")
            if recent_events:
                st.dataframe(
                    _event_frame(recent_events),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.markdown(
                    "<div style='padding:22px 14px;text-align:center'>"
                    "<div style='font-size:28px;margin-bottom:8px'>✓</div>"
                    "<div style='font-weight:750;color:#17243b'>No drift events recorded</div>"
                    "<div style='color:#718096;font-size:13px;margin-top:5px'>"
                    "Your event history will appear here after a live stream run.</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
    with right:
        with st.container(border=True):
            st.markdown("**Monitoring coverage**")
            coverage_rows = [
                ("CSV comparison", "Batch", "Two-file and split workflows"),
                ("Statistical detectors", "4 checks", "PSI, KS, Wasserstein, Jensen–Shannon"),
                ("Streaming", "Online", "Page-Hinkley and optional ADWIN"),
                ("Event history", "SQLite", "Persisted and exportable events"),
                ("Synthetic lab", "Testing", "Drift scenarios and model impact"),
            ]
            for label, tag, detail in coverage_rows:
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;gap:10px;"
                    f"align-items:center;padding:9px 0;border-bottom:1px solid #edf0f5'>"
                    f"<div><div style='font-weight:700;color:#17243b;font-size:13px'>{label}</div>"
                    f"<div style='color:#718096;font-size:12px'>{detail}</div></div>"
                    f"<span style='white-space:nowrap;background:#edf2ff;color:#315efb;"
                    f"padding:4px 8px;border-radius:12px;font-size:10px;font-weight:750'>{tag}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    st.markdown("### Workspace snapshot")
    snapshot_a, snapshot_b, snapshot_c = st.columns(3)
    with snapshot_a:
        with st.container(border=True):
            st.markdown("**Batch analysis**")
            if csv_state:
                st.metric("Features evaluated", f"{len(csv_state['report']):,}")
                st.caption("Latest CSV comparison is available.")
            else:
                st.markdown("No dataset comparison yet.")
                st.caption("Upload reference and current data to begin.")
    with snapshot_b:
        with st.container(border=True):
            st.markdown("**Streaming activity**")
            stream_state = st.session_state.get("last_stream_run")
            if stream_state:
                st.metric("Samples processed", f"{stream_state['rows_processed']:,}")
                st.caption(f"{len(stream_state['events']):,} events detected in the latest run.")
            else:
                st.markdown("No stream replay yet.")
                st.caption("Upload a time-ordered CSV to monitor incoming samples.")
    with snapshot_c:
        with st.container(border=True):
            st.markdown("**Synthetic experiment**")
            if experiment_state:
                st.metric("Latest scenario", experiment_state["drift_type"])
                st.caption(
                    f"Model accuracy: {experiment_state['results']['accuracy_before']:.3f} "
                    f"before · {experiment_state['results']['accuracy_after']:.3f} after."
                )
            else:
                st.markdown("No experiment run yet.")
                st.caption("Configure a scenario in the sidebar and run the synthetic lab.")

    if csv_state:
        st.markdown("### Latest uploaded-data analysis")
        latest_report = csv_state["report"]
        latest_flagged, latest_total = _decision_counts(latest_report)
        st.caption(
            f"{latest_total:,} numeric features evaluated · "
            f"{latest_flagged:,} flagged for drift"
        )
        st.dataframe(latest_report, use_container_width=True, hide_index=True)
    if experiment_state:
        result = experiment_state["results"]
        st.markdown("### Latest synthetic experiment")
        x1, x2, x3 = st.columns(3)
        x1.metric("Scenario", experiment_state["drift_type"])
        x2.metric("Accuracy before", f"{result['accuracy_before']:.3f}")
        x3.metric(
            "Accuracy after",
            f"{result['accuracy_after']:.3f}",
            delta=f"{result['accuracy_after'] - result['accuracy_before']:+.3f}",
        )


# =============================================================================
# CSV monitoring
# =============================================================================
elif page == "CSV monitoring":
    st.title("Dataset comparison")
    st.caption("Upload reference and current data to identify feature-level distribution changes.")

    upload_mode = st.radio(
        "Dataset input method",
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
            "Reference portion (%)", 20, 80, 70, 5,
            help="The first portion of rows becomes the baseline; the remaining rows become current data.",
        ) / 100.0

    with st.container(border=True):
        st.markdown("#### Dataset sources")
        with st.form("csv_drift_upload_form", clear_on_submit=False):
            if upload_mode == "Upload reference and current CSV files":
                file_a, file_b = st.columns(2)
                with file_a:
                    reference_file = st.file_uploader(
                        "Reference dataset (.csv)", type=["csv"], key="reference_csv"
                    )
                with file_b:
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
                "Run drift analysis", type="primary", use_container_width=True
            )

    if analyze_upload:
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
                "missing and non-finite values are excluded from calculations."
            )
            st.dataframe(
                report[
                    [
                        "Feature", "Reference missing", "Current missing",
                        "Reference finite n", "Current finite n",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("No missing values found in the analyzed numeric features.")

        flagged, total = _decision_counts(report)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Reference rows", f"{len(reference_frame):,}")
        k2.metric("Current rows", f"{len(current_frame):,}")
        k3.metric("Features analyzed", f"{len(report):,}")
        k4.metric("Features flagged", f"{flagged:,}")

        results_tab, distribution_tab, quality_tab = st.tabs(
            ["Feature results", "Distribution explorer", "Data quality"]
        )

        with results_tab:
            st.markdown("#### Feature-level detector results")
            decision_options = ["All"] + sorted(
                report["Decision"].dropna().astype(str).unique().tolist()
            ) if "Decision" in report.columns else ["All"]
            selected_decision = st.selectbox(
                "Filter by decision", decision_options, key="csv_decision_filter"
            )
            visible_report = report
            if selected_decision != "All" and "Decision" in report.columns:
                visible_report = report[
                    report["Decision"].astype(str) == selected_decision
                ]
            st.caption(
                f"Showing {len(visible_report):,} of {len(report):,} analyzed features."
            )
            st.dataframe(
                visible_report,
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Export drift report (CSV)",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="driftwatch_csv_drift_report.csv",
                mime="text/csv",
                key="export_csv_drift_report",
            )

        with distribution_tab:
            st.markdown("#### Compare feature distributions")
            selected_feature = st.selectbox(
                "Feature to inspect",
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
                color_discrete_map={
                    "Reference": "#315efb",
                    "Current": "#f59e0b",
                },
                title=f"Reference vs current · {selected_feature}",
            )
            fig.update_layout(height=430)
            st.plotly_chart(_plot_layout(fig), use_container_width=True)

        with quality_tab:
            st.markdown("#### Dataset quality checks")
            quality_columns = [
                column for column in [
                    "Feature",
                    "Reference missing",
                    "Current missing",
                    "Reference finite n",
                    "Current finite n",
                ] if column in report.columns
            ]
            if quality_columns:
                st.dataframe(
                    report[quality_columns],
                    use_container_width=True,
                    hide_index=True,
                )
            st.caption(
                "Missing and non-finite values are excluded from the numeric "
                "drift calculations. Review row counts before interpreting alerts."
            )
    else:
        st.info("Upload CSV dataset(s) to generate feature-level drift metrics.")


# =============================================================================
# Live streaming monitoring
# =============================================================================
elif page == "Live monitoring":
    st.title("Live stream monitoring")
    st.caption(
        "Replay rows from a CSV as a stream, establish a reference window, "
        "and persist detected drift events to the event store."
    )

    with st.container(border=True):
        st.markdown("#### Stream source and detector configuration")
        stream_file = st.file_uploader(
            "Upload stream data (.csv)", type=["csv"], key="stream_csv"
        )
        stream_a, stream_b, stream_c = st.columns(3)
        with stream_a:
            reference_window = st.number_input(
                "Reference window", min_value=10, max_value=10000, value=200, step=10
            )
        with stream_b:
            current_window = st.number_input(
                "Current window", min_value=10, max_value=10000, value=100, step=10
            )
        with stream_c:
            check_interval = st.number_input(
                "Check interval", min_value=1, max_value=1000, value=25, step=1
            )

        stream_d, stream_e, stream_f = st.columns(3)
        with stream_d:
            psi_threshold = st.number_input(
                "PSI alert threshold", min_value=0.0, max_value=5.0, value=0.2, step=0.05
            )
        with stream_e:
            enable_page_hinkley = st.checkbox("Enable Page-Hinkley", value=True)
        with stream_f:
            enable_adwin = st.checkbox("Enable ADWIN (if River installed)", value=False)

        stream_preview = None
        numeric_columns = []
        if stream_file is not None:
            try:
                stream_preview = load_csv(stream_file)
                numeric_columns = stream_preview.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_columns:
                    selected_stream_features = st.multiselect(
                        "Numeric features to monitor",
                        numeric_columns,
                        default=numeric_columns[: min(3, len(numeric_columns))],
                        key="stream_features",
                    )
                else:
                    selected_stream_features = []
                    st.warning("The uploaded CSV has no numeric columns to monitor.")
            except (TypeError, ValueError) as exc:
                selected_stream_features = []
                st.error(str(exc))
        else:
            stream_preview = None
            selected_stream_features = []

        run_stream = st.button(
            "Process stream and detect drift",
            type="primary",
            use_container_width=True,
            disabled=stream_file is None or not selected_stream_features,
        )

    # Contextual workspace content prevents the page from becoming an empty
    # configuration form before a stream has been processed.
    if stream_preview is None:
        st.markdown("### How live monitoring works")
        step_a, step_b, step_c = st.columns(3)
        with step_a:
            with st.container(border=True):
                st.markdown("**01 · Choose a stream**")
                st.caption(
                    "Upload a CSV containing time-ordered observations. "
                    "Each row is replayed as an incoming sample."
                )
        with step_b:
            with st.container(border=True):
                st.markdown("**02 · Set the baseline**")
                st.caption(
                    "Choose reference and current window sizes, then select "
                    "the numeric features that should be monitored."
                )
        with step_c:
            with st.container(border=True):
                st.markdown("**03 · Inspect drift signals**")
                st.caption(
                    "Review emitted events, detector results and the persisted "
                    "history after processing the stream."
                )
    else:
        st.markdown("### Stream dataset preview")
        preview_left, preview_right = st.columns([1, 2])
        with preview_left:
            with st.container(border=True):
                st.metric("Rows available", f"{len(stream_preview):,}")
                st.metric("Columns", f"{len(stream_preview.columns):,}")
                st.metric("Numeric features", f"{len(numeric_columns):,}")
                st.caption(
                    f"Selected for monitoring: {len(selected_stream_features):,}"
                )
        with preview_right:
            with st.container(border=True):
                st.markdown("**Sample records**")
                st.dataframe(
                    stream_preview.head(6),
                    use_container_width=True,
                    hide_index=True,
                )

    if run_stream:
        try:
            # Re-read from the uploader so the CSV loader applies the same
            # validation and size/encoding rules as the batch upload workflow.
            stream_frame = load_csv(stream_file)
            stream_values = stream_frame[selected_stream_features].apply(
                pd.to_numeric, errors="coerce"
            )
            finite_mask = np.isfinite(stream_values.to_numpy(dtype=float)).all(axis=1)
            valid_stream = stream_values.loc[finite_mask]
            skipped_rows = int((~finite_mask).sum())
            required_rows = int(reference_window) + int(current_window)
            if len(valid_stream) < required_rows:
                raise ValueError(
                    f"At least {required_rows} finite rows are required for the selected "
                    f"reference and current windows; found {len(valid_stream)}."
                )

            monitor = StreamingDriftMonitor(
                reference_window_size=int(reference_window),
                current_window_size=int(current_window),
                check_interval=int(check_interval),
                psi_threshold=float(psi_threshold),
                features=selected_stream_features,
                enable_adwin=bool(enable_adwin),
                enable_page_hinkley=bool(enable_page_hinkley),
            )
            emitted = []
            progress = st.progress(0, text="Processing stream...")
            records = valid_stream.to_dict(orient="records")
            for index, row in enumerate(records):
                emitted.extend(monitor.update(row))
                if index % max(1, len(records) // 100) == 0 or index + 1 == len(records):
                    progress.progress(
                        (index + 1) / len(records),
                        text=f"Processed {index + 1:,} of {len(records):,} samples",
                    )
            progress.empty()

            persistable = []
            for event in emitted:
                enriched = dict(event)
                enriched["severity"] = _severity_from_event(enriched)
                persistable.append(enriched)
            stored_ids = event_store.append_many(persistable)
            st.session_state["last_stream_run"] = {
                "snapshot": monitor.snapshot(),
                "events": emitted,
                "stored_ids": stored_ids,
                "rows_processed": len(valid_stream),
                "rows_skipped": skipped_rows,
                "features": selected_stream_features,
            }
            st.success(
                f"Stream processing complete. {len(valid_stream):,} rows processed; "
                f"{len(emitted):,} drift events detected and {len(stored_ids):,} persisted."
            )
            if skipped_rows:
                st.warning(
                    f"{skipped_rows:,} rows containing missing or non-finite values "
                    "were excluded before streaming."
                )
        except (TypeError, ValueError) as exc:
            st.error(str(exc))

    last_run = st.session_state.get("last_stream_run")
    if last_run:
        st.markdown("### Stream run summary")
        snap = last_run["snapshot"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Samples processed", f"{last_run['rows_processed']:,}")
        s2.metric("Samples seen", f"{snap['samples_seen']:,}")
        s3.metric("Drifting features", f"{len(snap['drifting_features']):,}")
        s4.metric("Events persisted", f"{len(last_run['stored_ids']):,}")
        st.caption(
            f"Reference window: {snap['reference_samples']:,} · "
            f"Current window: {snap['current_samples']:,} · "
            f"Features: {', '.join(last_run['features'])}"
        )
        if last_run["events"]:
            st.markdown("### Events detected in this run")
            st.dataframe(
                _event_frame(last_run["events"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No drift events were emitted during this stream replay.")


# =============================================================================
# Persistent event history
# =============================================================================
elif page == "Event history":
    st.title("Drift event history")
    st.caption("Search and export drift events persisted in the local SQLite event store.")

    all_events = event_store.query(limit=1000)
    all_features = sorted({str(event["feature"]) for event in all_events})
    filter_a, filter_b, filter_c = st.columns(3)
    with filter_a:
        feature_filter = st.selectbox("Feature", ["All"] + all_features)
    with filter_b:
        decision_filter = st.selectbox("Decision", ["All", "Drift", "No drift"])
    with filter_c:
        severity_filter = st.selectbox("Severity", ["All", "high", "medium", "low"])

    limit = st.selectbox("Rows per page", [25, 50, 100, 250], index=1)
    offset = st.number_input("Offset", min_value=0, max_value=100000, value=0, step=int(limit))
    query_args = {
        "feature": None if feature_filter == "All" else feature_filter,
        "decision": None if decision_filter == "All" else decision_filter,
        "severity": None if severity_filter == "All" else severity_filter,
        "limit": int(limit),
        "offset": int(offset),
    }
    filtered_events = event_store.query(**query_args)
    total_filtered = event_store.count(feature=query_args["feature"])

    h1, h2, h3 = st.columns(3)
    h1.metric("Total stored events", f"{event_total:,}")
    h2.metric("Matching events loaded", f"{len(filtered_events):,}")
    h3.metric("Selected feature events", f"{total_filtered:,}")

    if filtered_events:
        st.dataframe(
            _event_frame(filtered_events),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No events match the selected filters.")

    export_a, export_b = st.columns(2)
    with export_a:
        st.download_button(
            "Export filtered history (CSV)",
            data=event_store.export_csv(**query_args).encode("utf-8"),
            file_name="driftwatch_event_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with export_b:
        st.download_button(
            "Export filtered history (JSON)",
            data=event_store.export_json(**query_args).encode("utf-8"),
            file_name="driftwatch_event_history.json",
            mime="application/json",
            use_container_width=True,
        )


# =============================================================================
# Synthetic experiment lab
# =============================================================================
elif page == "Synthetic lab":
    st.title("Synthetic drift laboratory")
    st.caption("Configure a controlled drift scenario, generate data, and evaluate statistical signals and predictive impact.")

    with st.container(border=True):
        st.markdown("#### Experiment configuration")
        config_a, config_b = st.columns(2)
        with config_a:
            n_samples = st.slider(
                "Number of samples", 500, 10000, 3000, step=500,
                key="synthetic_n_samples",
            )
            drift_type = st.selectbox(
                "Drift scenario",
                ["No drift", "Feature drift", "Covariate drift", "Concept drift"],
                key="synthetic_drift_type",
            )
        with config_b:
            drift_strength = st.slider(
                "Drift strength", 0.1, 3.0, 1.0, 0.1,
                key="synthetic_drift_strength",
            )
            drift_start = st.slider(
                "Drift starts at (%)", 40, 90, 65, 5,
                key="synthetic_drift_start",
            )
        random_state = st.number_input(
            "Random seed", min_value=0, max_value=9999, value=42,
            key="synthetic_random_state",
        )
        st.caption(
            "These settings apply only to the synthetic experiment. "
            "They do not affect CSV comparison or live stream monitoring."
        )

    if st.button("Run drift experiment", type="primary"):
        with st.spinner("Generating data and evaluating model performance..."):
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
        st.info("Configure the scenario in the sidebar and run the experiment.")
    else:
        exp = st.session_state["experiment"]
        X, split, results = exp["X"], exp["split"], exp["results"]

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
        feature = st.selectbox(
            "Feature to inspect", list(X.columns), key="synthetic_feature"
        )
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
        st.plotly_chart(_plot_layout(fig), use_container_width=True)

        st.markdown("### 02 · Statistical and online detectors")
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
                    "Decision": "Drift" if psi >= 0.2 else (
                        "Possible drift" if psi >= 0.1 else "No drift"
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

        p1, p2 = st.columns(2)
        p1.metric("PSI", f"{psi:.4f}")
        p1.caption("Population Stability Index; thresholds are practical heuristics.")
        p2.metric("KS p-value", f"{ks_p:.4g}")
        p2.caption("A small p-value indicates evidence that sample distributions differ.")

        st.markdown("### 03 · Model performance")
        performance = pd.DataFrame(
            {
                "Period": ["Before drift", "After drift"],
                "Accuracy": [results["accuracy_before"], results["accuracy_after"]],
                "F1 score": [results["f1_before"], results["f1_after"]],
            }
        )
        perf_fig = px.bar(
            performance.melt("Period", var_name="Metric", value_name="Score"),
            x="Metric",
            y="Score",
            color="Period",
            barmode="group",
            range_y=[0, 1],
            color_discrete_map={"Before drift": "#2563eb", "After drift": "#f59e0b"},
            title="Predictive performance comparison",
        )
        st.plotly_chart(_plot_layout(perf_fig), use_container_width=True)
        st.dataframe(performance, use_container_width=True, hide_index=True)

        with st.expander("Experiment interpretation"):
            st.write(
                "The reference period establishes the baseline distribution. The current "
                "period is compared against it. A drift alert indicates a distributional "
                "change; it does not automatically prove model quality has degraded. "
                "Confirm impact using labelled outcomes and performance metrics."
            )
