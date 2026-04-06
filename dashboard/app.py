import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

st.set_page_config(
    page_title="Hybrid Drift Detector",
    page_icon="🔍",
    layout="wide"
)

# ── Load data ─────────────────────────────────────────────────────
@st.cache_data
def load_data():
    results  = pd.read_csv("data/final_results.csv")
    drift    = pd.read_csv("data/drift_scores.csv")
    raw      = pd.read_csv("data/user_activity_logs.csv")
    return results, drift, raw

results, drift_df, raw_df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────
st.sidebar.title("Controls")
all_users    = sorted(results["user_id"].unique())
selected     = st.sidebar.selectbox("Select user", all_users)
show_all     = st.sidebar.checkbox("Show all users overview", value=False)
threshold    = st.sidebar.slider("Alert threshold", 0.0, 1.0, 0.5, 0.05)
results["final_alert"] = results["risk_score"] >= threshold

# ── Header ────────────────────────────────────────────────────────
st.title("Hybrid Automata + ML Behavioral Drift Detector")
st.caption("Theory of Computation · Graduate Project")

# ── Top KPIs ─────────────────────────────────────────────────────
alerts      = results[results["final_alert"]]
flagged_u   = alerts["user_id"].nunique()
total_u     = results["user_id"].nunique()
high_conf   = alerts[alerts["confidence"] == "high"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total users",        total_u)
c2.metric("Flagged users",      flagged_u)
c3.metric("Alert days",         len(alerts))
c4.metric("High-confidence",    len(high_conf))

st.divider()

# ── Overview: all users heatmap ───────────────────────────────────
if show_all:
    st.subheader("Risk score heatmap — all users over time")
    pivot = results.pivot_table(
        index="user_id", columns="day", values="risk_score", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                   vmin=0, vmax=1)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("Day")
    ax.set_ylabel("User")
    plt.colorbar(im, ax=ax, label="Risk score")
    plt.tight_layout()
    st.pyplot(fig)
    st.divider()

# ── Per-user panel ────────────────────────────────────────────────
st.subheader(f"User profile — {selected}")
user_res   = results[results["user_id"] == selected].sort_values("day")
user_drift = drift_df[drift_df["user_id"] == selected].sort_values("day")
user_raw   = raw_df[raw_df["user_id"] == selected]
is_bad     = user_raw["is_malicious"].iloc[0]

status_col = "red" if is_bad else "green"
status_lbl = "MALICIOUS (ground truth)" if is_bad else "NORMAL (ground truth)"
st.markdown(f"**Status:** :{status_col}[{status_lbl}]")

# ── Risk timeline chart ───────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(12, 3))
days = user_res["day"]
ax2.fill_between(days, user_res["risk_score"],
                 alpha=0.15, color="#E24B4A")
ax2.plot(days, user_res["risk_score"],
         color="#E24B4A", lw=1.5, label="Risk score")
ax2.plot(days, user_res["drift_score"],
         color="#7F77DD", lw=1, linestyle="--", label="DFA drift")
ax2.plot(days, user_res["anomaly_score"],
         color="#1D9E75", lw=1, linestyle=":", label="ML anomaly")
ax2.axhline(threshold, color="gray", lw=0.8,
            linestyle="-.", label=f"Threshold ({threshold})")
ax2.set_ylim(0, 1.05)
ax2.set_xlabel("Day")
ax2.set_ylabel("Score")
ax2.legend(fontsize=8)
ax2.set_title(f"Signal timeline — {selected}", fontsize=10)
plt.tight_layout()
st.pyplot(fig2)

# ── Event distribution ────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Event distribution**")
    ev_counts = user_raw["event"].value_counts()
    fig3, ax3 = plt.subplots(figsize=(5, 3.5))
    colors = ["#E24B4A" if "bulk" in e or "priv" in e or
              "usb" in e or "after" in e or "mass" in e or
              "sensitive" in e or "vpn" in e or "enum" in e
              else "#7F77DD" for e in ev_counts.index]
    ax3.barh(ev_counts.index, ev_counts.values, color=colors)
    ax3.set_xlabel("Count")
    normal_p = mpatches.Patch(color="#7F77DD", label="Normal")
    threat_p = mpatches.Patch(color="#E24B4A", label="Threat")
    ax3.legend(handles=[normal_p, threat_p], fontsize=7)
    plt.tight_layout()
    st.pyplot(fig3)

with col2:
    st.markdown("**Alert days detail**")
    user_alerts = user_res[user_res["final_alert"]]
    if len(user_alerts):
        st.dataframe(
            user_alerts[["day","risk_score","drift_score",
                         "nfa_score","anomaly_score","confidence"]]
            .sort_values("risk_score", ascending=False)
            .reset_index(drop=True),
            use_container_width=True
        )
    else:
        st.success("No alerts for this user.")

# ── DFA automata info ─────────────────────────────────────────────
st.divider()
st.subheader("Automata diagnostics")
d1, d2, d3 = st.columns(3)
avg_drift  = user_res["drift_score"].mean()
max_drift  = user_res["drift_score"].max()
alert_days = user_res["final_alert"].sum()
d1.metric("Avg drift score", f"{avg_drift:.3f}")
d2.metric("Peak drift score", f"{max_drift:.3f}")
d3.metric("Alert days", int(alert_days))

# ── Raw events table ──────────────────────────────────────────────
with st.expander("Raw event log"):
    st.dataframe(
        user_raw[["timestamp","event","day","is_malicious"]]
        .sort_values("timestamp").reset_index(drop=True),
        use_container_width=True
    )