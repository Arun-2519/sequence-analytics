"""
dashboard.py — Production Streamlit dashboard for Sequence Analytics Platform
Run: streamlit run dashboard.py
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from analytics_platform import SequenceAnalyticsPlatform
from src.evaluation.tracker import model_leaderboard, calibration_data
from src.features.patterns import analyze_patterns
from src.features.engineer import engineer_features, get_feature_columns

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sequence Analytics Platform",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .metric-card h3 { color: #e94560; font-size: 2rem; margin: 0; }
    .metric-card p  { color: #a8b2d8; font-size: 0.85rem; margin: 0; }
    .forecast-box {
        background: linear-gradient(135deg, #0f3460 0%, #1a1a2e 100%);
        border: 2px solid #e94560;
        border-radius: 16px;
        padding: 1.5rem;
        margin: 0.5rem 0;
    }
    .strength-strong { color: #00d4aa; font-weight: bold; }
    .strength-medium { color: #ffd700; font-weight: bold; }
    .strength-weak   { color: #ff6b6b; font-weight: bold; }
    .stTabs [data-baseweb="tab"] { font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────────────
@st.cache_resource
def get_platform():
    return SequenceAnalyticsPlatform()


platform = get_platform()


def strength_html(s: str) -> str:
    cls = f"strength-{s.lower()}"
    return f'<span class="{cls}">{s}</span>'


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🔢 Sequence Analytics")
    st.caption("Production Forecasting Platform")
    st.divider()

    count = platform.get_count()
    st.metric("Total Records", f"{count:,}")

    st.divider()
    st.subheader("📥 Data Ingestion")
    paste_data = st.text_area(
        "Paste alternating-line data:",
        placeholder="2606212186\n4\n2606212185\n2\n...",
        height=180,
    )
    if st.button("⬆️ Import Data", use_container_width=True, type="primary"):
        if paste_data.strip():
            ins, dup, errs = platform.ingest(paste_data)
            st.success(f"✅ Inserted: {ins}  |  Duplicates: {dup}")
            if errs:
                st.warning(f"⚠️ {len(errs)} parse errors")
            st.rerun()
        else:
            st.error("No data provided")

    st.divider()
    st.subheader("➕ Add Single Observation")
    col_a, col_b = st.columns(2)
    with col_a:
        new_period = st.text_input("Period #", placeholder="2606212187")
    with col_b:
        new_value  = st.number_input("Value", 0, 9, step=1)
    if st.button("Add & Update", use_container_width=True):
        if new_period:
            ok = platform.update(new_period, int(new_value), retrain=False)
            st.success("Added!" if ok else "Duplicate (skipped)")
            st.rerun()

    st.divider()
    st.subheader("🧠 Model Training")
    if st.button("🚀 Train All Models", use_container_width=True, type="primary"):
        with st.spinner("Training... this may take a moment"):
            metrics = platform.train()
        if metrics:
            st.success("✅ Training complete!")
        else:
            st.warning("Need ≥50 records to train")

    if st.button("🔮 Generate Forecast", use_container_width=True):
        st.session_state["forecast"] = platform.forecast()
        if st.session_state["forecast"] is None:
            st.warning("Train models first")


# ══════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ══════════════════════════════════════════════════════════════════════════
df_raw = platform.get_data()

if df_raw.empty:
    st.title("🔢 Sequence Analytics Platform")
    st.info("👈 Use the sidebar to import data and start analysis.")
    st.stop()

# Compute features and analysis
feat_df  = engineer_features(df_raw)
analysis = analyze_patterns(df_raw)
v_series = df_raw["result_value"]

# ── FORECAST BANNER ────────────────────────────────────────────────────────
if "forecast" in st.session_state and st.session_state["forecast"]:
    fc = st.session_state["forecast"]
    st.markdown('<div class="forecast-box">', unsafe_allow_html=True)
    st.subheader("🎯 Latest Forecast")
    fc_cols = st.columns([2, 1, 1, 1, 1])
    with fc_cols[0]:
        st.metric("Predicted Value", fc["predicted_value"])
        st.caption(f"Confidence: {fc['confidence_score']:.1%}")
    with fc_cols[1]:
        st.markdown("**Top Candidates**")
        for c in fc["top_candidates"]:
            st.write(f"{c['rank']}. **{c['value']}** → {c['probability']:.1%}")
    with fc_cols[2]:
        d = fc["derived"]
        st.markdown("**Color**")
        st.write(f"🟢 Green: {d['color']['green']:.1%}")
        st.write(f"🔴 Red: {d['color']['red']:.1%}")
    with fc_cols[3]:
        st.markdown("**Size**")
        st.write(f"🔵 Big: {d['size']['big']:.1%}")
        st.write(f"⚪ Small: {d['size']['small']:.1%}")
    with fc_cols[4]:
        st.markdown("**Strength**")
        s = fc["strength"]
        st.markdown(f"Value: {strength_html(s['value'])}", unsafe_allow_html=True)
        st.markdown(f"Color: {strength_html(s['color'])}", unsafe_allow_html=True)
        st.markdown(f"Size:  {strength_html(s['size'])}", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── TABS ───────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Overview",
    "📈 Historical",
    "🔍 Patterns",
    "🧮 Transition Matrix",
    "📉 Randomness Tests",
    "🤖 Models",
    "🔮 Forecast History",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 0: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.header("Overview")
    r1 = st.columns(4)
    with r1[0]:
        st.markdown(f'<div class="metric-card"><h3>{len(df_raw):,}</h3><p>Total Records</p></div>', unsafe_allow_html=True)
    with r1[1]:
        entropy = analysis.get("entropy", 0)
        st.markdown(f'<div class="metric-card"><h3>{entropy:.3f}</h3><p>Sequence Entropy</p></div>', unsafe_allow_html=True)
    with r1[2]:
        max_streak = analysis.get("max_streak", 0)
        st.markdown(f'<div class="metric-card"><h3>{max_streak}</h3><p>Max Streak</p></div>', unsafe_allow_html=True)
    with r1[3]:
        chi_p = analysis.get("chi_square", {}).get("p_value", 1)
        st.markdown(f'<div class="metric-card"><h3>{chi_p:.3f}</h3><p>Chi² p-value</p></div>', unsafe_allow_html=True)

    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🎲 Digit Frequency")
        freq = analysis.get("digit_frequencies", {})
        fig = px.bar(
            x=list(freq.keys()), y=list(freq.values()),
            color=list(freq.values()),
            color_continuous_scale="Blues",
            labels={"x": "Digit", "y": "Frequency"},
        )
        fig.add_hline(y=0.1, line_dash="dash", line_color="red", annotation_text="Expected (10%)")
        fig.update_layout(showlegend=False, height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("🔬 Randomness Verdict")
        verdict = analysis.get("randomness_verdict", {})
        if verdict.get("behaves_randomly"):
            st.success("✅ Sequence behaves consistently with randomness")
        elif verdict.get("predictive_signal_exists"):
            st.warning("⚠️ Predictive structure detected")
        else:
            st.info("🔄 Mixed signals")
        for sig in verdict.get("signals_detected", []):
            st.write(f"• {sig}")
        st.caption(verdict.get("entropy_assessment", ""))
        st.caption(verdict.get("summary", ""))

    col2 = st.columns(3)
    color_d = analysis.get("color_dist", {})
    size_d  = analysis.get("size_dist", {})
    parity_d= analysis.get("parity_dist", {})

    with col2[0]:
        fig = px.pie(values=list(color_d.values()), names=list(color_d.keys()),
                     title="Color Distribution",
                     color_discrete_map={"green": "#00d4aa", "red": "#e94560"})
        fig.update_layout(height=260, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with col2[1]:
        fig = px.pie(values=list(size_d.values()), names=list(size_d.keys()),
                     title="Size Distribution",
                     color_discrete_map={"small": "#4d96ff", "big": "#ff6b6b"})
        fig.update_layout(height=260, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with col2[2]:
        fig = px.pie(values=list(parity_d.values()), names=list(parity_d.keys()),
                     title="Odd/Even Distribution",
                     color_discrete_map={"odd": "#ffd700", "even": "#a8b2d8"})
        fig.update_layout(height=260, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1: HISTORICAL
# ═══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.header("Historical Sequence")
    last_n = st.slider("Show last N records", 50, min(1000, len(df_raw)), 200)
    df_view = df_raw.tail(last_n).reset_index(drop=True)
    df_view["index"] = df_view.index

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_view.index, y=df_view["result_value"],
        mode="lines+markers", name="Result Value",
        marker=dict(size=4, color=df_view["result_value"], colorscale="Viridis"),
        line=dict(width=1, color="rgba(100,180,255,0.4)"),
    ))
    fig.update_layout(title="Result Values Over Time", height=350,
                      yaxis=dict(tickvals=list(range(10))),
                      xaxis_title="Sequence Index", yaxis_title="Value")
    st.plotly_chart(fig, use_container_width=True)

    col_h = st.columns(2)
    with col_h[0]:
        # Rolling mean
        roll_mean = v_series.rolling(20).mean()
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(y=v_series.tail(last_n).values, mode="lines",
                                   name="Raw", opacity=0.4, line=dict(color="#4d96ff")))
        fig2.add_trace(go.Scatter(y=roll_mean.tail(last_n).values, mode="lines",
                                   name="20-period MA", line=dict(color="#e94560", width=2)))
        fig2.update_layout(title="Rolling Mean (window=20)", height=280, margin=dict(t=40))
        st.plotly_chart(fig2, use_container_width=True)
    with col_h[1]:
        # Rolling entropy
        if f"roll_entropy_20" in feat_df.columns:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                y=feat_df["roll_entropy_20"].tail(last_n).values, mode="lines",
                fill="tozeroy", line=dict(color="#00d4aa"),
            ))
            fig3.update_layout(title="Rolling Entropy (window=20)", height=280, margin=dict(t=40))
            st.plotly_chart(fig3, use_container_width=True)

    st.subheader("🔥 Streak Detection")
    streaks_col = feat_df["streak_len"].tail(last_n) if "streak_len" in feat_df.columns else pd.Series([1]*last_n)
    fig4 = px.bar(y=streaks_col.values, color=streaks_col.values,
                  color_continuous_scale="YlOrRd", labels={"y": "Streak Length"})
    fig4.update_layout(height=230, showlegend=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig4, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2: PATTERNS
# ═══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.header("Pattern Analysis")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Markov Analysis")
        trans_probs = analysis.get("transition_probs", [])
        if trans_probs:
            tp_df = pd.DataFrame(trans_probs,
                                  index=[str(i) for i in range(10)],
                                  columns=[str(i) for i in range(10)])
            fig = px.imshow(tp_df, color_continuous_scale="Blues",
                            labels=dict(x="Next", y="Current", color="Prob"),
                            title="Markov Transition Probabilities")
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Autocorrelation")
        acf_data = analysis.get("autocorr", {}).get("acf", {})
        if acf_data:
            lags = list(acf_data.keys())
            vals = list(acf_data.values())
            colors = ["#e94560" if abs(v) > 2/np.sqrt(len(df_raw)) else "#4d96ff" for v in vals]
            fig = go.Figure(go.Bar(x=lags, y=vals, marker_color=colors))
            fig.add_hline(y=2/np.sqrt(len(df_raw)), line_dash="dash", line_color="orange",
                          annotation_text="95% CI")
            fig.add_hline(y=-2/np.sqrt(len(df_raw)), line_dash="dash", line_color="orange")
            fig.update_layout(title="Autocorrelation Function", height=300,
                              xaxis_title="Lag", yaxis_title="ACF")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Rolling Statistics")
    rs = analysis.get("rolling_stats", {})
    if rs:
        rows = []
        for w, stats_ in rs.items():
            rows.append({"Window": w, **stats_})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("Distribution Stability")
    ds = analysis.get("distribution_stability", {})
    if ds:
        col3, col4 = st.columns(2)
        with col3:
            st.metric("KS Statistic", f"{ds.get('ks_statistic', 0):.4f}")
            st.metric("Mean Drift", f"{ds.get('mean_drift', 0):.4f}")
        with col4:
            if ds.get("stable"):
                st.success(f"✅ {ds.get('note', '')}")
            else:
                st.warning(f"⚠️ {ds.get('note', '')}")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3: TRANSITION MATRIX
# ═══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.header("Transition Matrix Visualization")
    trans_counts = analysis.get("transition_counts", [])
    trans_probs  = analysis.get("transition_probs", [])
    view_type    = st.radio("Display", ["Probabilities", "Counts"], horizontal=True)

    data = trans_probs if view_type == "Probabilities" else trans_counts
    if data:
        fig = px.imshow(
            data,
            x=[str(i) for i in range(10)],
            y=[str(i) for i in range(10)],
            color_continuous_scale="RdBu_r" if view_type == "Probabilities" else "Blues",
            labels=dict(x="Next Value", y="Current Value", color=view_type),
            text_auto=".2f" if view_type == "Probabilities" else True,
            title=f"10×10 Transition {view_type}",
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

        # Most likely transitions
        st.subheader("Top-5 Most Likely Transitions")
        rows = []
        for i in range(10):
            for j in range(10):
                rows.append({"From": i, "To": j, "Probability": round(float(trans_probs[i][j]), 4),
                             "Count": int(trans_counts[i][j])})
        top5 = pd.DataFrame(rows).sort_values("Probability", ascending=False).head(10)
        st.dataframe(top5.reset_index(drop=True), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4: RANDOMNESS TESTS
# ═══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.header("Randomness & Statistical Tests")

    chi  = analysis.get("chi_square", {})
    runs = analysis.get("runs_test", {})
    acf  = analysis.get("autocorr", {})
    entr = analysis.get("entropy", 0)
    entr_ratio = analysis.get("entropy_ratio", 0)

    cols = st.columns(3)
    with cols[0]:
        st.subheader("Chi-Square Test")
        st.metric("Statistic", f"{chi.get('statistic', 0):.4f}")
        st.metric("p-value", f"{chi.get('p_value', 1):.4f}")
        if chi.get("significant"):
            st.error(f"⚠️ {chi.get('interpretation')}")
        else:
            st.success(f"✅ {chi.get('interpretation')}")

    with cols[1]:
        st.subheader("Runs Test (Wald-Wolfowitz)")
        st.metric("Runs", runs.get("runs", 0))
        st.metric("Z-Statistic", f"{runs.get('z_statistic', 0):.4f}")
        st.metric("p-value", f"{runs.get('p_value', 1):.4f}")
        if runs.get("significant"):
            st.error(f"⚠️ {runs.get('interpretation')}")
        else:
            st.success(f"✅ {runs.get('interpretation')}")

    with cols[2]:
        st.subheader("Entropy Analysis")
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=entr_ratio * 100,
            title={"text": "Entropy Ratio (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00d4aa"},
                "steps": [
                    {"range": [0, 70], "color": "#e94560"},
                    {"range": [70, 90], "color": "#ffd700"},
                    {"range": [90, 100], "color": "#00d4aa"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": 95},
            },
            delta={"reference": 100, "suffix": "%"}
        ))
        fig.update_layout(height=280)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(analysis.get("randomness_verdict", {}).get("entropy_assessment", ""))

    st.subheader("Full Randomness Verdict")
    verdict = analysis.get("randomness_verdict", {})
    vcols = st.columns(2)
    with vcols[0]:
        st.write(f"**Predictive Signal Exists:** {'Yes' if verdict.get('predictive_signal_exists') else 'No'}")
        st.write(f"**Behaves Randomly:** {'Yes' if verdict.get('behaves_randomly') else 'No'}")
        st.write(f"**Summary:** {verdict.get('summary', '')}")
    with vcols[1]:
        sigs = verdict.get("signals_detected", [])
        if sigs:
            st.warning("Signals Detected:")
            for sig in sigs:
                st.write(f"• {sig}")
        else:
            st.success("No anomalies detected")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5: MODELS
# ═══════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.header("Model Comparison & Leaderboard")

    lb = model_leaderboard(platform.engine)
    if lb.empty:
        st.info("No model performance data yet. Train models first.")
    else:
        st.subheader("🏆 Model Leaderboard")

        fig = px.bar(
            lb, x="model_name", y="avg_accuracy",
            color="avg_accuracy", color_continuous_scale="Viridis",
            labels={"avg_accuracy": "Avg Accuracy", "model_name": "Model"},
            title="Model Accuracy Comparison",
        )
        fig.add_hline(y=0.1, line_dash="dash", line_color="red",
                      annotation_text="Random Baseline (10%)")
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            lb.style.background_gradient(subset=["avg_accuracy", "avg_f1"], cmap="YlGn"),
            use_container_width=True,
        )

    st.subheader("📊 Performance Metrics Detail")
    perf_df = pd.read_sql("SELECT * FROM model_performance ORDER BY recorded_at DESC", con=platform.engine)
    if not perf_df.empty:
        fig2 = go.Figure()
        for metric in ["accuracy", "f1_score", "precision", "recall"]:
            latest = perf_df.groupby("model_name")[metric].mean().reset_index()
            fig2.add_trace(go.Bar(name=metric.replace("_", " ").title(),
                                   x=latest["model_name"], y=latest[metric]))
        fig2.update_layout(barmode="group", height=350, title="Metrics by Model")
        st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 6: FORECAST HISTORY
# ═══════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.header("Forecast History")
    hist = platform.forecast_engine.get_forecast_history(100)
    if hist.empty:
        st.info("No forecast history yet. Generate a forecast first.")
    else:
        st.subheader("Recent Predictions")
        display_cols = ["prediction_time", "predicted_value", "confidence_score", "model_name"]
        st.dataframe(hist[display_cols].head(50), use_container_width=True)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist["prediction_time"], y=hist["predicted_value"],
            mode="markers+lines", name="Predicted",
            marker=dict(size=8, color=hist["confidence_score"],
                        colorscale="Plasma", showscale=True),
        ))
        fig.update_layout(title="Predicted Values Over Time",
                          xaxis_title="Time", yaxis_title="Predicted Value",
                          height=350)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Confidence Distribution")
        fig2 = px.histogram(hist, x="confidence_score", nbins=20,
                             color_discrete_sequence=["#4d96ff"],
                             title="Confidence Score Distribution")
        fig2.update_layout(height=280)
        st.plotly_chart(fig2, use_container_width=True)
