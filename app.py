import os
import time
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from awrpm import AWRPM, discretize_dataframe
from baselines import FixedWindowMiner, ADWINWindowMiner, SupportOnlyAWRPM
from metrics import evaluate_method

st.set_page_config(page_title="AW-RPM Stream Monitor", layout="wide")

# Subtle custom CSS for polished KPI cards & header spacing
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: rgba(49, 134, 255, 0.08);
        border: 1px solid rgba(49, 134, 255, 0.25);
        border-radius: 12px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AW-RPM: Adaptive-Window Rare Pattern Mining")
st.caption("Interactive stream simulation, lifecycle tracking, tri-factor ranking, and preventive decision support")

# --- Sidebar: Domain Presets & Parameters ---
st.sidebar.header("1. Domain Preset")
domain = st.sidebar.selectbox(
    "Application Domain",
    [
        "Custom",
        "Banking / UPI Fraud (Recency-focused)",
        "Cybersecurity (Fast-reaction)",
        "Predictive Maintenance (Persistence-focused)",
    ],
)

default_alpha, default_beta = 0.30, 0.40
if "Banking" in domain:
    default_alpha, default_beta = 0.25, 0.50
elif "Cybersecurity" in domain:
    default_alpha, default_beta = 0.20, 0.55
elif "Maintenance" in domain:
    default_alpha, default_beta = 0.20, 0.25

st.sidebar.header("2. AW-RPM Parameters")
min_sup = st.sidebar.slider("minSup (rarity threshold)", 0.01, 0.15, 0.04, 0.005)
eta = st.sidebar.slider("Window step η", 0.05, 0.40, 0.15, 0.05)
theta_lo = st.sidebar.slider("θ_lo (grow threshold)", 0.05, 0.45, 0.25, 0.05)
theta_hi = st.sidebar.slider("θ_hi (shrink threshold)", 0.30, 0.90, 0.55, 0.05)
m_trend = st.sidebar.slider("m (trend windows)", 1, 5, 2)
alpha = st.sidebar.slider("α (Rarity weight)", 0.0, 1.0, default_alpha, 0.05)
beta = st.sidebar.slider(
    "β (Recency weight)",
    0.0,
    max(0.0, round(1.0 - alpha, 2)),
    min(default_beta, round(1.0 - alpha, 2)),
    0.05,
)
gamma = max(0.0, round(1.0 - alpha - beta, 2))
st.sidebar.write(f"γ (Persistence weight): **{gamma}**")
top_k = st.sidebar.slider("Top-k patterns", 3, 20, 10)

# --- Data Loading ---
default_csv = os.path.join("data", "awrpm_synthetic_10k.csv")
default_gt = os.path.join("data", "awrpm_ground_truth_10k.csv")

col_up1, col_up2 = st.columns([2, 1])
with col_up1:
    uploaded = st.file_uploader("Upload any stream CSV (or use built-in 10k dataset)", type=["csv"])
with col_up2:
    uploaded_gt = st.file_uploader("Optional Ground-Truth CSV", type=["csv"])

if uploaded is not None:
    raw_df = pd.read_csv(uploaded)
    data_source = uploaded.name
elif os.path.exists(default_csv):
    raw_df = pd.read_csv(default_csv)
    data_source = default_csv
else:
    st.info("Upload any CSV file to begin.")
    st.stop()

if uploaded_gt is not None:
    gt_df = pd.read_csv(uploaded_gt)
elif os.path.exists(default_gt) and uploaded is None:
    gt_df = pd.read_csv(default_gt)
else:
    gt_df = None

raw_df.columns = [str(c).strip() for c in raw_df.columns]

# --- Dataset Adapter ---
with st.expander("Dataset Mapping & Feature Selection (for any online CSV)", expanded=uploaded is not None):
    c_map1, c_map2, c_map3 = st.columns(3)
    common_labels = ["is_anomaly", "Class", "class", "Label", "label", "target", "Target", "Normal/Attack", "attack_cat", "y"]
    label_options = ["(None - Discovery Only)"] + list(raw_df.columns)
    default_lbl_idx = 0
    for cand in common_labels:
        if cand in raw_df.columns:
            default_lbl_idx = label_options.index(cand)
            break

    with c_map1:
        label_col = st.selectbox("Target Anomaly Label Column", label_options, index=default_lbl_idx)

    with c_map2:
        if label_col != "(None - Discovery Only)":
            unique_vals = raw_df[label_col].dropna().unique().tolist()
            normal_guess = unique_vals[0]
            for v in unique_vals:
                if str(v).strip().lower() in ("0", "0.0", "normal", "benign", "false"):
                    normal_guess = v
                    break
            normal_val = st.selectbox("Value representing NORMAL traffic", unique_vals, index=unique_vals.index(normal_guess))
        else:
            normal_val = None
            st.caption("No label selected; Precision/Recall will be skipped.")

    with c_map3:
        max_rows = st.number_input(
            "Max rows to stream",
            min_value=300,
            max_value=max(300, len(raw_df)),
            value=min(len(raw_df), 10000),
            step=1000,
        )

    ignore_cols = {"record_id", "timestamp", "Timestamp", "Time", "id", "ID", "is_anomaly", "pattern_id"}
    if label_col != "(None - Discovery Only)":
        ignore_cols.add(label_col)
    candidate_features = [c for c in raw_df.columns if c not in ignore_cols]
    default_features = candidate_features[:10] if len(candidate_features) > 10 else candidate_features
    selected_features = st.multiselect(
        "Feature columns to mine (6–12 recommended)",
        candidate_features,
        default=default_features,
    )

if not selected_features:
    st.warning("Select at least 2 feature columns above.")
    st.stop()

df = raw_df.iloc[: int(max_rows)].copy().reset_index(drop=True)
if label_col != "(None - Discovery Only)":
    df["is_anomaly"] = (df[label_col] != normal_val).astype(int)
    has_labels = True
else:
    df["is_anomaly"] = 0
    has_labels = False

st.caption(
    f"Ready: **{data_source}** — streaming **{len(df):,}** rows using **{len(selected_features)}** features"
    + (f" (anomalies: {int(df['is_anomaly'].sum()):,})" if has_labels else " (unlabeled mode)")
)

# --- Run Simulation ---
if st.button("Run AW-RPM & Baselines Simulation", type="primary"):
    with st.spinner("Running AW-RPM, Fixed Window, ADWIN, and Support-Only ablation..."):
        exclude_for_mining = tuple(c for c in df.columns if c not in selected_features)
        records = discretize_dataframe(df, exclude_cols=exclude_for_mining)
        common = dict(min_sup=min_sup, c_min=2, step_size=100, top_k=top_k)

        res_aw = evaluate_method(
            "AW-RPM (Full)",
            lambda: AWRPM(
                **common, w_init=250, w_max=600,
                theta_lo=theta_lo, theta_hi=theta_hi, eta=eta,
                m_trend=m_trend, alpha=alpha, beta=beta, gamma=gamma,
            ).run_stream(records),
            df, gt_df=gt_df, top_k=top_k,
        )
        res_fx = evaluate_method(
            "Fixed Window (w=250)",
            lambda: FixedWindowMiner(w=250, **common).run_stream(records),
            df, gt_df=gt_df, top_k=top_k,
        )
        res_ad = evaluate_method(
            "ADWIN Baseline",
            lambda: ADWINWindowMiner(**common, w_min=80, w_max=600).run_stream(records),
            df, gt_df=gt_df, top_k=top_k,
        )
        res_su = evaluate_method(
            "Support-Only (Ablation)",
            lambda: SupportOnlyAWRPM(
                **common, w_init=250, w_max=600,
                theta_lo=theta_lo, theta_hi=theta_hi, eta=eta, m_trend=m_trend,
            ).run_stream(records),
            df, gt_df=gt_df, top_k=top_k,
        )

        raw_aw = res_aw.pop("_raw")
        raw_fx = res_fx.pop("_raw")
        raw_ad = res_ad.pop("_raw")
        raw_su = res_su.pop("_raw")

        st.session_state["sim_results"] = {
            "summary_df": pd.DataFrame([res_aw, res_fx, res_ad, res_su]),
            "raw_aw": raw_aw,
            "raw_fx": raw_fx,
            "raw_ad": raw_ad,
            "raw_su": raw_su,
            "top_k": top_k,
            "has_labels": has_labels,
            "weights": (alpha, beta, gamma),
        }

if "sim_results" not in st.session_state:
    st.info("Click **Run AW-RPM & Baselines Simulation** above to generate interactive visualizations.")
    st.stop()

sim = st.session_state["sim_results"]
summary_df = sim["summary_df"]
raw_aw = sim["raw_aw"]
raw_fx = sim["raw_fx"]
raw_ad = sim["raw_ad"]
k_val = sim["top_k"]
w_alpha, w_beta, w_gamma = sim["weights"]

STAGE_COLORS = {
    "Emerging": "background-color: rgba(255, 165, 0, 0.25); color: #ffae42; font-weight: 600;",
    "New": "background-color: rgba(49, 134, 255, 0.25); color: #6fb1ff; font-weight: 600;",
    "Fading": "background-color: rgba(34, 138, 73, 0.25); color: #50e389; font-weight: 600;",
    "Expired": "background-color: rgba(128, 128, 128, 0.20); color: #9aa0a6;",
}

def style_stage(val):
    return STAGE_COLORS.get(val, "")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Live Stream Player",
    "Detection Quality & Radar",
    "Window Behavior (wₜ & Fₜ)",
    "Ranking, Delay & Resources",
    "Dataset & Ground Truth",
])

# --- TAB 1: Playable Live Stream Player ---
with tab1:
    outputs = raw_aw["window_outputs"]
    trace_df = pd.DataFrame(raw_aw["window_trace"])
    num_win = len(outputs)

    if num_win == 0:
        st.warning("No windows processed. Ensure dataset has at least 250 rows.")
    else:
        ctrl_col1, ctrl_col2 = st.columns([3, 1])
        with ctrl_col1:
            win_idx = st.slider("Inspect Window #", 1, num_win, min(15, num_win))
        with ctrl_col2:
            st.write("")
            play_btn = st.button("Play Stream Animation", use_container_width=True)

        placeholder = st.empty()

        def render_window(w_pos: int):
            w_out = outputs[w_pos - 1]
            w_tr = trace_df.iloc[:w_pos]
            action_str = trace_df.iloc[w_pos - 1]["resize_action"].upper()

            with placeholder.container():
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Window # (Record)", f"{w_out['window_id']} ({w_out['end_record']:,})")
                k2.metric("Window Size (wₜ)", w_out["window_size"], delta=action_str)
                k3.metric("Fluctuation (Fₜ)", f"{w_out['fluctuation_Ft']:.4f}")
                k4.metric("Rare Patterns Tracked", trace_df.iloc[w_pos - 1]["rare_count"])

                # Interactive Plotly trace up to current window
                fig_live = go.Figure()
                fig_live.add_trace(go.Scatter(
                    x=w_tr["end_record"], y=w_tr["window_size"],
                    mode="lines+markers", name="wₜ (AW-RPM)",
                    line=dict(color="#3186ff", width=2.5),
                    fill="tozeroy", fillcolor="rgba(49,134,255,0.12)",
                ))
                fig_live.update_layout(
                    title="Live Adaptive Window Size (wₜ)",
                    xaxis_title="Stream Record Index",
                    yaxis_title="Window Size",
                    height=260,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig_live, use_container_width=True, key=f"live_wt_{w_pos}_{play_btn}")

                if w_out["top_k"]:
                    top_df = pd.DataFrame(w_out["top_k"])
                    c_left, c_right = st.columns([1.2, 1])

                    with c_left:
                        # Stacked Tri-Factor Score Decomposition
                        comp_df = pd.DataFrame({
                            "Pattern": top_df["pattern_str"],
                            "Rarity (α·ρ)": top_df["rarity"] * w_alpha,
                            "Recency (β·τ)": top_df["recency"] * w_beta,
                            "Persistence (γ·π)": top_df["persistence"] * w_gamma,
                        }).iloc[::-1]
                        fig_bar = px.bar(
                            comp_df,
                            y="Pattern",
                            x=["Rarity (α·ρ)", "Recency (β·τ)", "Persistence (γ·π)"],
                            orientation="h",
                            title=f"Top-{k_val} Tri-Factor Score Breakdown",
                            color_discrete_sequence=["#3186ff", "#ff9f43", "#228a49"],
                        )
                        fig_bar.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), legend_title="")
                        st.plotly_chart(fig_bar, use_container_width=True, key=f"live_bar_{w_pos}_{play_btn}")

                    with c_right:
                        # Lifecycle Stage Donut
                        stage_counts = top_df["stage"].value_counts().reset_index()
                        stage_counts.columns = ["Stage", "Count"]
                        fig_pie = px.pie(
                            stage_counts, names="Stage", values="Count", hole=0.52,
                            title="Lifecycle Stage Mix (Top-k)",
                            color="Stage",
                            color_discrete_map={"Emerging": "#ff9f43", "New": "#3186ff", "Fading": "#228a49", "Expired": "#727676"},
                        )
                        fig_pie.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_pie, use_container_width=True, key=f"live_pie_{w_pos}_{play_btn}")

                    st.markdown(f"**Top-{k_val} Preventive Decision Table (Window {w_out['window_id']})**")
                    disp = top_df[["pattern_str", "stage", "support", "score", "action", "reason"]].copy()
                    disp.columns = ["Pattern", "Stage", "Support", "Score", "Recommended Action", "Plain-Language Reason"]
                    st.dataframe(
                        disp.style.map(style_stage, subset=["Stage"]).format({"Support": "{:.4f}", "Score": "{:.3f}"}),
                        use_container_width=True,
                    )
                else:
                    st.info("No rare patterns observed in this window.")

        if play_btn:
            for step in range(1, num_win + 1, max(1, num_win // 25)):
                render_window(step)
                time.sleep(0.08)
            render_window(num_win)
        else:
            render_window(win_idx)

# --- TAB 2: Detection Quality & Radar ---
with tab2:
    st.subheader("Detection Quality & Multi-Metric Radar")
    st.dataframe(summary_df, use_container_width=True)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        if sim["has_labels"]:
            melt_df = summary_df.melt(id_vars="Method", value_vars=["Precision", "Recall", "F1"], var_name="Metric", value_name="Score")
            fig_prf = px.bar(
                melt_df, x="Method", y="Score", color="Metric", barmode="group",
                title="Precision, Recall, and F1-Score Comparison",
                color_discrete_sequence=["#3186ff", "#228a49", "#ff9f43"],
            )
            fig_prf.update_layout(yaxis_range=[0, 1.05], height=380)
            st.plotly_chart(fig_prf, use_container_width=True, key="tab2_prf")
        else:
            st.info("Unlabeled mode: select a label column to plot Precision, Recall, and F1.")

    with c2:
        # Normalized Radar Chart across key dimensions
        max_tp = max(1.0, summary_df["Throughput_rec_s"].max())
        radar_cats = ["Recall", "Precision", "F1", f"NDCG@{k_val}", "Speed (Norm)"]
        fig_rad = go.Figure()
        for _, r in summary_df.iterrows():
            vals = [r["Recall"], r["Precision"], r["F1"], r[f"NDCG@{k_val}"], r["Throughput_rec_s"] / max_tp]
            fig_rad.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=radar_cats + [radar_cats[0]], fill="toself", name=r["Method"]))
        fig_rad.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Multi-Dimensional Method Profile",
            height=380,
        )
        st.plotly_chart(fig_rad, use_container_width=True, key="tab2_radar")

# --- TAB 3: Window Behavior ---
with tab3:
    st.subheader("Adaptive Window Size (wₜ) & Rare-Pattern Fluctuation (Fₜ)")
    t_aw = pd.DataFrame(raw_aw["window_trace"])
    t_fx = pd.DataFrame(raw_fx["window_trace"])
    t_ad = pd.DataFrame(raw_ad["window_trace"])

    fig_w = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, subplot_titles=("Sliding Window Size (wₜ)", "Rare-Pattern Fluctuation (Fₜ)"))
    fig_w.add_trace(go.Scatter(x=t_aw["end_record"], y=t_aw["window_size"], name="AW-RPM (Full)", line=dict(color="#3186ff", width=2.5)), row=1, col=1)
    fig_w.add_trace(go.Scatter(x=t_fx["end_record"], y=t_fx["window_size"], name="Fixed Window", line=dict(color="#9aa0a6", dash="dash")), row=1, col=1)
    fig_w.add_trace(go.Scatter(x=t_ad["end_record"], y=t_ad["window_size"], name="ADWIN Baseline", line=dict(color="#ff9f43")), row=1, col=1)

    fig_w.add_trace(go.Scatter(x=t_aw["end_record"], y=t_aw["fluctuation_Ft"], name="Fluctuation Fₜ", line=dict(color="#3186ff"), fill="tozeroy", fillcolor="rgba(49,134,255,0.10)"), row=2, col=1)
    fig_w.add_hline(y=theta_hi, line_dash="dash", line_color="#de2d29", annotation_text=f"θ_hi={theta_hi} (Shrink)", row=2, col=1)
    fig_w.add_hline(y=theta_lo, line_dash="dash", line_color="#228a49", annotation_text=f"θ_lo={theta_lo} (Grow)", row=2, col=1)

    fig_w.update_layout(height=560, hovermode="x unified")
    fig_w.update_xaxes(title_text="Stream Record Index", row=2, col=1)
    st.plotly_chart(fig_w, use_container_width=True, key="tab3_window")

# --- TAB 4: Ranking, Delay & Resources ---
with tab4:
    st.subheader("Earliness, Ranking Quality, Resources & Benign-Surge Impact")
    c1, c2 = st.columns(2)
    with c1:
        delay_df = summary_df.dropna(subset=["Avg_Delay_Records"])
        if not delay_df.empty:
            fig_d = px.bar(
                delay_df, y="Method", x="Avg_Delay_Records", orientation="h",
                title="Average Detection Delay (Lower is Better)",
                color="Method", text="Avg_Delay_Records",
            )
            fig_d.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_d, use_container_width=True, key="tab4_delay")
        else:
            st.info("Detection delay requires a ground-truth schedule CSV.")

    with c2:
        fig_bubble = px.scatter(
            summary_df, x="Throughput_rec_s", y="Recall", size="Peak_Mem_MB",
            color="Method", text="Method",
            title="Speed vs. Recall (Bubble Size = Peak Memory MB)",
        )
        fig_bubble.update_traces(textposition="top center")
        fig_bubble.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig_bubble, use_container_width=True, key="tab4_bubble")

    st.dataframe(
        summary_df[
            [
                "Method", "Avg_Delay_Records", "Lost_On_Shrink_%",
                f"Precision@{k_val}", f"NDCG@{k_val}",
                "Throughput_rec_s", "Peak_Mem_MB", "Benign_False_Flags",
            ]
        ],
        use_container_width=True,
    )

# --- TAB 5: Dataset & Ground Truth ---
with tab5:
    st.subheader("Stream Dataset Preview & Anomaly Timeline")
    if sim["has_labels"]:
        anom_bins = df.assign(bin=(df.index // 200) * 200).groupby("bin")["is_anomaly"].sum().reset_index()
        fig_anom = px.area(anom_bins, x="bin", y="is_anomaly", title="True Anomalies per 200-Record Bucket", labels={"bin": "Record Index", "is_anomaly": "Anomaly Count"})
        fig_anom.update_layout(height=260)
        st.plotly_chart(fig_anom, use_container_width=True, key="tab5_anom")
    st.dataframe(df.head(50), use_container_width=True)
    if gt_df is not None:
        st.subheader("Injected Ground-Truth Schedule")
        st.dataframe(gt_df, use_container_width=True)