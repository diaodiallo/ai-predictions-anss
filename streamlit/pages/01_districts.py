# streamlit/pages/01_districts.py
# ─────────────────────────────────────────────
# ANSS Guinée — Vue par district
# ─────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import base64

def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

st.set_page_config(
    page_title="ANSS — Districts",
    page_icon="📍",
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
def load_shap():
    shap_vals = joblib.load("../models/shap_values_full.pkl")
    shap_exp  = joblib.load("../models/shap_expected_value.pkl")
    config    = joblib.load("../models/model_config.pkl")
    return shap_vals, shap_exp, config

df = load_predictions()
shap_vals, shap_exp, config = load_shap()
communes_conakry = ["Dixinn", "Kaloum", "Matam", "Matoto", "Ratoma"]

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:20px;'>
        <h2 style='color:white;'>📍 Districts</h2>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    annee = st.selectbox(
        "📅 Année",
        options=sorted(df["year"].unique(), reverse=True)
    )
    semaines = sorted(df[df["year"] == annee]["week"].unique())
    semaine  = st.selectbox(
        "📆 Semaine",
        options=semaines,
        index=len(semaines) - 1
    )
    districts = sorted(df["district_name"].unique())
    district  = st.selectbox(
        "📍 District",
        options=districts
    )
    maladies = sorted(df["disease"].unique())
    maladie  = st.selectbox(
        "🦠 Maladie",
        options=["Toutes"] + maladies
    )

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
            📍 District : {district} — Semaine {annee}W{semaine:02d}
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# Filtrer les données
# ─────────────────────────────────────────────
df_district = df[df["district_name"] == district].copy()

if maladie != "Toutes":
    df_district_sem = df_district[
        (df_district["year"]    == annee) &
        (df_district["week"]    == semaine) &
        (df_district["disease"] == maladie)
    ]
else:
    df_district_sem = df_district[
        (df_district["year"] == annee) &
        (df_district["week"] == semaine)
    ]

# ─────────────────────────────────────────────
# Métriques district
# ─────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    nb_alertes = df_district_sem["ALERT_predit"].sum()
    st.metric("🚨 Alertes prédites", int(nb_alertes))

with col2:
    proba_max = df_district_sem["proba_alerte"].max()
    st.metric("📊 Probabilité max", f"{proba_max:.1%}")

with col3:
    nb_maladies = df_district_sem[
        df_district_sem["ALERT_predit"] == 1
    ]["disease"].nunique()
    st.metric("🦠 Maladies concernées", int(nb_maladies))

st.markdown("---")

# ─────────────────────────────────────────────
# Alertes par maladie + SHAP
# ─────────────────────────────────────────────
col_gauche, col_droite = st.columns([1, 1])

with col_gauche:
    st.markdown("#### 🦠 Alertes prédites par maladie")

    # Filtrer par maladie si sélectionnée
    if maladie != "Toutes":
        df_sem_alert = df_district[
            (df_district["year"]         == annee) &
            (df_district["week"]         == semaine) &
            (df_district["disease"]      == maladie) &
            (df_district["ALERT_predit"] == 1)
        ].sort_values("proba_alerte", ascending=False)
    else:
        df_sem_alert = df_district[
            (df_district["year"]         == annee) &
            (df_district["week"]         == semaine) &
            (df_district["ALERT_predit"] == 1)
        ].sort_values("proba_alerte", ascending=False)

    if len(df_sem_alert) > 0:
        for _, row in df_sem_alert.iterrows():
            couleur = (
                COLORS["alert"]   if row["proba_alerte"] >= 0.9
                else COLORS["warning"] if row["proba_alerte"] >= 0.85
                else COLORS["normal"]
            )
            st.markdown(f"""
            <div style='
                background:{couleur}15;
                border-left:4px solid {couleur};
                padding:10px 14px;
                margin:5px 0;
                border-radius:6px;
            '>
                <b>🦠 {row['disease']}</b>
                <span style='float:right;
                             font-size:13px;
                             color:{couleur};
                             font-weight:bold;'>
                    P={row['proba_alerte']:.3f}
                </span><br>
                <span style='font-size:12px; color:gray;'>
                    ⚠️ Alerte prédite — investigation recommandée
                </span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success("✅ Aucune alerte prédite cette semaine")

with col_droite:
    st.markdown("#### 🔍 Pourquoi cette alerte ?")

    if len(df_district_sem) > 0 and nb_alertes > 0:

        # Laisser l'utilisateur choisir quelle alerte expliquer
        maladies_alertes = df_district_sem[
            df_district_sem["ALERT_predit"] == 1
        ]["disease"].tolist()

        maladie_shap = st.selectbox(
            "Expliquer l'alerte pour :",
            options=maladies_alertes
        )

        # Trouver la ligne correspondante
        pos = df[
            (df["district_name"] == district) &
            (df["year"]          == annee) &
            (df["week"]          == semaine) &
            (df["disease"]       == maladie_shap)
        ].index[0]

        test_idx = df.index.get_loc(pos)

        if test_idx < len(shap_vals):
            shap_obs   = shap_vals[test_idx]
            feat_names = config["features"]

            top_idx    = np.argsort(np.abs(shap_obs))[-10:][::-1]
            top_shap   = shap_obs[top_idx]
            top_names  = [feat_names[j] for j in top_idx]
            colors_shap = [
                COLORS["alert"] if v > 0
                else COLORS["primary"]
                for v in top_shap
            ]

            proba_shap = df[
                (df["district_name"] == district) &
                (df["year"]          == annee) &
                (df["week"]          == semaine) &
                (df["disease"]       == maladie_shap)
            ]["proba_alerte"].values[0]

            fig_shap = go.Figure(go.Bar(
                x=top_shap[::-1],
                y=top_names[::-1],
                orientation="h",
                marker_color=colors_shap[::-1],
            ))
            fig_shap.add_vline(
                x=0, line_color="black",
                line_width=1, opacity=0.5
            )
            fig_shap.update_layout(
                height=350,
                margin={"t": 20, "b": 10},
                xaxis_title="Valeur SHAP",
                yaxis_title="",
                showlegend=False,
                title=f"{maladie_shap} — P(alerte) = {proba_shap:.3f}"
            )
            st.plotly_chart(fig_shap,
                           use_container_width=True)
            st.info(
                "🔴 Rouge = facteur qui augmente le risque\n\n"
                "🔵 Bleu  = facteur qui réduit le risque"
            )
    else:
        st.info("Aucune alerte à expliquer cette semaine.")

st.markdown("---")

# ─────────────────────────────────────────────
# Historique du district
# ─────────────────────────────────────────────
st.markdown("#### 📈 Historique des alertes prédites — 2024-2025")

if maladie != "Toutes":
    df_hist = df_district[
        df_district["disease"] == maladie
    ].copy()
else:
    df_hist = df_district.groupby(
        ["year", "week"]
    ).agg(
        ALERT_predit = ("ALERT_predit", "sum"),
        proba_alerte = ("proba_alerte", "max")
    ).reset_index()

df_hist = df_hist.sort_values(["year", "week"])
df_hist["periode_label"] = (
    df_hist["year"].astype(str) + "W" +
    df_hist["week"].astype(str).str.zfill(2)
)

fig_hist = go.Figure()

fig_hist.add_trace(go.Scatter(
    x=df_hist["periode_label"],
    y=df_hist["proba_alerte"],
    mode="lines",
    name="Probabilité d'alerte",
    line=dict(color=COLORS["primary"], width=2),
    fill="tozeroy",
    fillcolor="rgba(6, 90, 130, 0.1)"
))

fig_hist.add_trace(go.Scatter(
    x=df_hist["periode_label"],
    y=df_hist["ALERT_predit"],
    mode="markers",
    name="Alerte prédite",
    marker=dict(
        color=COLORS["alert"],
        size=8, symbol="circle"
    )
))

fig_hist.add_hline(
    y=0.798,
    line_dash="dash",
    line_color="gray",
    annotation_text="Seuil 0.798"
)

fig_hist.update_layout(
    height=300,
    margin={"t": 10},
    xaxis=dict(tickangle=45, nticks=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)

st.plotly_chart(fig_hist, use_container_width=True)