# justincase/dashboard.py

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="EEG Federated Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #050816;
    }

    .block-container {
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: white !important;
    }

    div[data-testid="metric-container"] {
        background: linear-gradient(
            135deg,
            rgba(24,28,47,1),
            rgba(38,45,71,1)
        );

        border: 1px solid rgba(255,255,255,0.08);

        padding: 18px;

        border-radius: 18px;

        box-shadow:
            0px 0px 20px rgba(0,0,0,0.35);
    }

    div[data-testid="metric-container"] label {
        color: #9ca3af !important;
    }

    div[data-testid="metric-container"] div {
        color: white !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# TITLE
# =========================================================

st.title(
    "🧠 EEG Federated Learning Dashboard"
)

st.markdown(
    """
    Real-Time Byzantine-Robust Privacy-Preserving
    Federated EEG Learning Monitoring System
    """
)

# =========================================================
# METRICS FILE
# =========================================================

METRICS_FILE = Path(
    "justincase/results/metrics.json"
)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("Dashboard Controls")

refresh_rate = st.sidebar.slider(
    "Refresh Rate (seconds)",
    1,
    10,
    2
)

theme = st.sidebar.selectbox(
    "Chart Theme",
    [
        "plotly_dark",
        "plotly",
        "ggplot2"
    ]
)

# =========================================================
# LOAD METRICS
# =========================================================

if not METRICS_FILE.exists():

    st.error(
        "metrics.json not found.\n\nRun the server first."
    )

    st.stop()

try:

    with open(METRICS_FILE, "r") as f:

        metrics = json.load(f)

except Exception as e:

    st.error(
        f"Error reading metrics.json\n\n{e}"
    )

    st.stop()

# =========================================================
# EMPTY FILE CHECK
# =========================================================

if len(metrics) == 0:

    st.warning(
        "Metrics file exists but is empty."
    )

    st.stop()

# =========================================================
# DATAFRAME
# =========================================================

df = pd.DataFrame(metrics)

# =========================================================
# FIX COLUMN NAMES + MISSING VALUES
# =========================================================

if "f1" in df.columns:
    df["f1_score"] = df["f1"]

required_cols = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "round_time",
    "encryption_time",
    "decryption_time"
]

for col in required_cols:

    if col not in df.columns:

        df[col] = 0.0

df = df.fillna(0)

# =========================================================
# LATEST VALUES
# =========================================================

latest = df.iloc[-1]

# =========================================================
# TOP METRICS
# =========================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Training Round",
    int(latest["round"])
)

c2.metric(
    "Accuracy",
    f"{latest['accuracy']:.4f}"
)

c3.metric(
    "F1 Score",
    f"{latest['f1_score']:.4f}"
)

c4.metric(
    "Round Time",
    f"{latest['round_time']:.2f}s"
)

st.markdown("---")

# =========================================================
# PERFORMANCE CHARTS
# =========================================================

left, right = st.columns(2)

# ---------------------------------------------------------
# ACCURACY
# ---------------------------------------------------------

with left:

    fig_acc = px.line(
        df,
        x="round",
        y="accuracy",
        markers=True,
        title="Accuracy Progression",
        template=theme
    )

    fig_acc.update_traces(
        line_width=4
    )

    fig_acc.update_layout(
        height=400
    )

    st.plotly_chart(
        fig_acc,
        use_container_width=True
    )

# ---------------------------------------------------------
# F1
# ---------------------------------------------------------

with right:

    fig_f1 = px.line(
        df,
        x="round",
        y="f1_score",
        markers=True,
        title="F1 Score Progression",
        template=theme
    )

    fig_f1.update_traces(
        line_width=4
    )

    fig_f1.update_layout(
        height=400
    )

    st.plotly_chart(
        fig_f1,
        use_container_width=True
    )

# =========================================================
# PRECISION + RECALL
# =========================================================

left2, right2 = st.columns(2)

with left2:

    fig_pr = go.Figure()

    fig_pr.add_trace(
        go.Scatter(
            x=df["round"],
            y=df["precision"],
            mode="lines+markers",
            name="Precision"
        )
    )

    fig_pr.add_trace(
        go.Scatter(
            x=df["round"],
            y=df["recall"],
            mode="lines+markers",
            name="Recall"
        )
    )

    fig_pr.update_layout(
        title="Precision vs Recall",
        template=theme,
        height=400
    )

    st.plotly_chart(
        fig_pr,
        use_container_width=True
    )

# =========================================================
# TIMING GRAPH
# =========================================================

with right2:

    fig_time = go.Figure()

    fig_time.add_trace(
        go.Scatter(
            x=df["round"],
            y=df["round_time"],
            mode="lines+markers",
            name="Round Time"
        )
    )

    fig_time.add_trace(
        go.Scatter(
            x=df["round"],
            y=df["encryption_time"],
            mode="lines+markers",
            name="Encryption"
        )
    )

    fig_time.add_trace(
        go.Scatter(
            x=df["round"],
            y=df["decryption_time"],
            mode="lines+markers",
            name="Decryption"
        )
    )

    fig_time.update_layout(
        title="System Timing Metrics",
        template=theme,
        height=400
    )

    st.plotly_chart(
        fig_time,
        use_container_width=True
    )

# =========================================================
# METRICS TABLE
# =========================================================

st.markdown("---")

st.subheader(
    "Detailed Training Metrics"
)

st.dataframe(
    df,
    use_container_width=True,
    height=400
)

# =========================================================
# AUTO REFRESH
# =========================================================

st.sidebar.success(
    f"Auto Refresh: {refresh_rate}s"
)

st.sidebar.info(
    f"Total Rounds Logged: {len(df)}"
)

# =========================================================
# REFRESH
# =========================================================

st.markdown(
    f"""
    <meta http-equiv="refresh"
    content="{refresh_rate}">
    """,
    unsafe_allow_html=True
)