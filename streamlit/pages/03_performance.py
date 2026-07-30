# streamlit/pages/03_performance.py
# ─────────────────────────────────────────────
# ANSS Guinée — Performance du modèle
# ─────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import base64
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report
)

def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

st.set_page_config(
    page_title="ANSS — Performance",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

COLORS = {
    "primary" : "#065A82",
    "alert"   : "#E74C3C",
    "normal"  : "#2ECC71",
    "warning" : "#E67E22",
    "bg"      : "#F4F8FB",
    "dark"    : "#0F2A3C",
    "white"   : "#FFFFFF",
}

st.markdown(f"""
<style>
    .main {{ background-color: {COLORS['bg']}; }}
    .stSidebar {{ background-color: {COLORS['primary']}; }}
    .block-container {{
        padding-top: 2rem !important;
        padding-bottom: 0rem !important;
    }}
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {{
        color: white !important;
    }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Chargement des données
# ─────────────────────────────────────────────
@st.cache_data
def load_predictions():
    return pd.read_csv(
        "../data/predictions/predictions_test.csv",
        encoding="utf-8-sig"
    )

@st.cache_resource
def load_model():
    config    = joblib.load("../models/model_config.pkl")
    shap_vals = joblib.load("../models/shap_values_full.pkl")
    shap_exp  = joblib.load("../models/shap_expected_value.pkl")
    return config, shap_vals, shap_exp

df = load_predictions()
config, shap_vals, shap_exp = load_model()

y_true  = df["ALERT_reel"].values
y_pred  = df["ALERT_predit"].values
y_proba = df["proba_alerte"].values

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:20px;'>
        <h2 style='color:white;'>📊 Performance</h2>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(f"""
    <div style='padding:10px;'>
        <p><b>Modèle</b> : LightGBM</p>
        <p><b>Train</b>  : {config['train_periode']}</p>
        <p><b>Test</b>   : {config['test_periode']}</p>
        <p><b>Seuil</b>  : {config['seuil']}</p>
        <p><b>Features</b> : {len(config['features'])}</p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# En-tête
# ─────────────────────────────────────────────
logo_b64 = image_to_base64("./images/logo.png")
col_logo, col_titre = st.columns([1, 8])

with col_logo:
    st.markdown(f"""
    <div style='padding-top:10px;'>
        <img src='data:image/png;base64,{logo_b64}'
             style='height:100px; width:120px;'>
    </div>
    """, unsafe_allow_html=True)

with col_titre:
    st.markdown(f"""
    <div>
        <h1 style='color:{COLORS["primary"]};
                   font-size:1.8rem;
                   font-weight:bold;
                   margin-bottom:2px;'>
            Agence Nationale de Surveillance Épidémiologique (ANSS)
        </h1>
        <p style='color:{COLORS["dark"]};
                  font-size:1.1rem;
                  margin-top:2px;'>
            📊 Performance du modèle — Test 2024-2025
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# Métriques principales
# ─────────────────────────────────────────────
st.markdown("#### 🎯 Métriques globales — Test 2024-2025")

col1, col2, col3, col4, col5 = st.columns(5)

auc_roc = roc_auc_score(y_true, y_proba)
auc_pr  = average_precision_score(y_true, y_proba)
report  = classification_report(
    y_true, y_pred, output_dict=True
)
f1        = report["1"]["f1-score"]
precision = report["1"]["precision"]
recall    = report["1"]["recall"]

with col1:
    st.metric("AUC-ROC",   f"{auc_roc:.3f}")
with col2:
    st.metric("AUC-PR",    f"{auc_pr:.3f}")
with col3:
    st.metric("F1-Alert",  f"{f1:.3f}")
with col4:
    st.metric("Precision", f"{precision:.3f}")
with col5:
    st.metric("Recall",    f"{recall:.3f}")

st.markdown("---")

# ─────────────────────────────────────────────
# Courbe ROC + Courbe PR
# ─────────────────────────────────────────────
st.markdown("#### 📈 Courbes ROC et Precision-Recall")

col_roc, col_pr = st.columns(2)

with col_roc:
    fpr, tpr, thresh_roc = roc_curve(y_true, y_proba)

    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"LightGBM (AUC = {auc_roc:.3f})",
        line=dict(color=COLORS["primary"], width=2.5)
    ))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Baseline aléatoire",
        line=dict(color="gray", dash="dot", width=1.2)
    ))

    # Point optimal
    idx_opt = np.argmin(np.abs(thresh_roc - config["seuil"]))
    fig_roc.add_trace(go.Scatter(
        x=[fpr[idx_opt]], y=[tpr[idx_opt]],
        mode="markers",
        name=f"Seuil = {config['seuil']}",
        marker=dict(
            color="black", size=12,
            symbol="star"
        )
    ))

    fig_roc.update_layout(
        height=380,
        xaxis_title="Taux Faux Positifs (FPR)",
        yaxis_title="Taux Vrais Positifs (TPR)",
        title="Courbe ROC",
        legend=dict(x=0.4, y=0.1),
        margin={"t": 40}
    )
    fig_roc.add_shape(
        type="rect",
        x0=0, y0=0.9, x1=1, y1=1,
        fillcolor="rgba(46,204,113,0.05)",
        line=dict(width=0)
    )
    st.plotly_chart(fig_roc, use_container_width=True)

with col_pr:
    prec, rec, thresh_pr = precision_recall_curve(
        y_true, y_proba
    )
    f1_pr    = 2 * prec * rec / (prec + rec + 1e-8)
    idx_best = f1_pr.argmax()
    baseline = y_true.mean()

    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(
        x=rec, y=prec,
        mode="lines",
        name=f"LightGBM (AUC-PR = {auc_pr:.3f})",
        line=dict(color=COLORS["primary"], width=2.5)
    ))
    fig_pr.add_hline(
        y=baseline,
        line_dash="dot",
        line_color="gray",
        annotation_text=f"Baseline = {baseline:.3f}"
    )
    fig_pr.add_trace(go.Scatter(
        x=[rec[idx_best]], y=[prec[idx_best]],
        mode="markers",
        name=f"F1 optimal = {f1_pr[idx_best]:.3f}",
        marker=dict(
            color="black", size=12,
            symbol="star"
        )
    ))
    fig_pr.update_layout(
        height=380,
        xaxis_title="Recall",
        yaxis_title="Precision",
        title="Courbe Precision-Recall",
        legend=dict(x=0.3, y=0.9),
        margin={"t": 40}
    )
    st.plotly_chart(fig_pr, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────
# Matrice de confusion
# ─────────────────────────────────────────────
st.markdown("#### 🔲 Matrice de confusion")

col_cm, col_interp = st.columns([1, 1])

with col_cm:
    cm     = confusion_matrix(y_true, y_pred)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

    fig_cm = go.Figure(go.Heatmap(
        z=cm_pct,
        x=["Prédit : Normal", "Prédit : Alerte"],
        y=["Réel : Normal",   "Réel : Alerte"],
        text=[[
            f"{cm[i][j]:,}<br>({cm_pct[i][j]:.1f}%)"
            for j in range(2)
        ] for i in range(2)],
        texttemplate="%{text}",
        colorscale=[
            [0, "#EBF5FB"],
            [1, COLORS["primary"]]
        ],
        showscale=False
    ))
    fig_cm.update_layout(
        height=320,
        margin={"t": 20},
        xaxis=dict(side="bottom"),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with col_interp:
    tn, fp, fn, tp = cm.ravel()
    st.markdown("##### Interprétation opérationnelle")
    st.markdown(f"""
    <div style='margin-top:20px;'>

    <div style='background:{COLORS["normal"]}15;
                border-left:4px solid {COLORS["normal"]};
                padding:10px; margin:8px 0;
                border-radius:6px;'>
        <b>✅ Vrais Négatifs : {tn:,} ({tn/(tn+fp)*100:.1f}%)</b><br>
        <span style='font-size:12px;'>
        Semaines normales correctement identifiées
        </span>
    </div>

    <div style='background:{COLORS["alert"]}15;
                border-left:4px solid {COLORS["alert"]};
                padding:10px; margin:8px 0;
                border-radius:6px;'>
        <b>🚨 Vrais Positifs : {tp:,} ({tp/(fn+tp)*100:.1f}%)</b><br>
        <span style='font-size:12px;'>
        Vraies alertes détectées par le modèle
        </span>
    </div>

    <div style='background:{COLORS["warning"]}15;
                border-left:4px solid {COLORS["warning"]};
                padding:10px; margin:8px 0;
                border-radius:6px;'>
        <b>⚠️ Faux Positifs : {fp:,} ({fp/(tn+fp)*100:.1f}%)</b><br>
        <span style='font-size:12px;'>
        Fausses alertes — investigations inutiles
        </span>
    </div>

    <div style='background:#F8F9FA;
                border-left:4px solid gray;
                padding:10px; margin:8px 0;
                border-radius:6px;'>
        <b>❌ Faux Négatifs : {fn:,} ({fn/(fn+tp)*100:.1f}%)</b><br>
        <span style='font-size:12px;'>
        Alertes manquées — surveillance humaine requise
        </span>
    </div>

    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# Importance des features SHAP
# ─────────────────────────────────────────────
st.markdown("#### 🔍 Importance globale des features — SHAP")

feat_names  = config["features"]
shap_means  = np.abs(shap_vals).mean(axis=0)
feat_importance = pd.DataFrame({
    "feature"    : feat_names,
    "importance" : shap_means
}).sort_values("importance", ascending=True).tail(20)

fig_shap = px.bar(
    feat_importance,
    x="importance",
    y="feature",
    orientation="h",
    color="importance",
    color_continuous_scale=[
        [0, "#AED6F1"],
        [1, COLORS["primary"]]
    ],
    labels={
        "importance" : "Importance SHAP moyenne",
        "feature"    : "Feature"
    }
)
fig_shap.update_layout(
    height=500,
    margin={"t": 10},
    showlegend=False,
    coloraxis_showscale=False
)
st.plotly_chart(fig_shap, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────
# Performance par maladie
# ─────────────────────────────────────────────
st.markdown("#### 🦠 Performance par maladie")

perf_maladie = []
for mal in sorted(df["disease"].unique()):
    df_mal  = df[df["disease"] == mal]
    y_t     = df_mal["ALERT_reel"].values
    y_p     = df_mal["ALERT_predit"].values
    y_pr    = df_mal["proba_alerte"].values

    if y_t.sum() > 0:
        try:
            auc = roc_auc_score(y_t, y_pr)
        except Exception:
            auc = np.nan
        rep = classification_report(
            y_t, y_p, output_dict=True,
            zero_division=0
        )
        perf_maladie.append({
            "Maladie"   : mal,
            "AUC-ROC"   : round(auc, 3),
            "F1"        : round(rep["1"]["f1-score"], 3),
            "Precision" : round(rep["1"]["precision"], 3),
            "Recall"    : round(rep["1"]["recall"], 3),
            "Nb alertes": int(y_t.sum())
        })

df_perf = pd.DataFrame(perf_maladie).sort_values(
    "AUC-ROC", ascending=False
)

# Colorier selon AUC-ROC
def color_auc(val):
    if val >= 0.9:
        return f"background-color: {COLORS['normal']}30"
    elif val >= 0.8:
        return f"background-color: {COLORS['warning']}30"
    else:
        return f"background-color: {COLORS['alert']}30"

st.dataframe(
    df_perf.style.applymap(
        color_auc, subset=["AUC-ROC"]
    ),
    use_container_width=True,
    height=500
)