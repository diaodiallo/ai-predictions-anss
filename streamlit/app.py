# streamlit/app.py
# ─────────────────────────────────────────────
# ANSS Guinée — Système de Surveillance IA
# Tableau de bord de prédiction épidémique
# ─────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import geopandas as gpd
import joblib
import os
import base64

def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

# ─────────────────────────────────────────────
# Configuration de la page
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ANSS — Surveillance IA",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Couleurs DHIS2
# ─────────────────────────────────────────────
COLORS = {
    "primary"  : "#065A82",
    "alert"    : "#E74C3C",
    "normal"   : "#2ECC71",
    "warning"  : "#E67E22",
    "bg"       : "#F4F8FB",
    "dark"     : "#0F2A3C",
    "white"    : "#FFFFFF",
}

# ─────────────────────────────────────────────
# CSS personnalisé 
# ─────────────────────────────────────────────
st.markdown(f"""
<style>
    .main {{
        background-color: {COLORS['bg']};
    }}
    .stSidebar {{
        background-color: {COLORS['primary']};
    }}
    .metric-card {{
        background-color: {COLORS['white']};
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid {COLORS['primary']};
    }}
    .alert-card {{
        background-color: #FFF5F5;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid {COLORS['alert']};
    }}
    .header-title {{
        color: {COLORS['primary']};
        font-size: 2rem;
        font-weight: bold;
    }}
    .block-container {{
        padding-top: 2rem !important;
        padding-bottom: 0rem !important;
    }}
    /* Texte sidebar en blanc */
    [data-testid="stSidebar"] label {{
        color: white !important;
    }}
    [data-testid="stSidebar"] p {{
        color: white !important;
    }}
    [data-testid="stSidebar"] span {{
        color: white !important;
    }}
    [data-testid="stSidebar"] .stSelectbox label {{
        color: white !important;
    }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Chargement des données — cache pour performance
# ─────────────────────────────────────────────
@st.cache_data
def load_predictions():
    df = pd.read_csv(
        "../data/predictions/predictions_test.csv",
        encoding="utf-8-sig"
    )
    return df

@st.cache_data
def load_geodata():
    gdf = gpd.read_file("../data/raw/gadm41_GIN_2.json")
    gdf = gdf.rename(columns={"NAME_2": "district_name"})
    gdf["district_name"] = gdf["district_name"].str.replace(
        " Prefecture", "", regex=False
    ).str.strip()
    gdf["district_name"] = gdf["district_name"].replace(
        "Yamou", "Yomou"
    )
    return gdf

@st.cache_resource
def load_model():
    model  = joblib.load("../models/lgb_final.pkl")
    config = joblib.load("../models/model_config.pkl")
    shap_vals = joblib.load("../models/shap_values_full.pkl")
    shap_exp  = joblib.load("../models/shap_expected_value.pkl")
    return model, config, shap_vals, shap_exp

# Charger les données
df          = load_predictions()
gdf         = load_geodata()
model, config, shap_vals, shap_exp = load_model()

# Communes Conakry
communes_conakry = ["Dixinn", "Kaloum", "Matam", "Matoto", "Ratoma"]

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding:20px;'>
        <h2 style='color:white;'>🏥 ANSS Guinée</h2>
        <p style='color:#02C39A; font-size:12px;'>
        Surveillance Épidémique IA
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Filtres
    annee = st.selectbox(
        "📅 Année",
        options=sorted(df["year"].unique(), reverse=True)
    )

    semaines = sorted(df[df["year"] == annee]["week"].unique())
    semaine  = st.selectbox(
        "📆 Semaine épidémiologique",
        options=semaines,
        index=len(semaines) - 1
    )

    st.markdown("---")
    st.markdown(f"""
    <p style='color:gray; font-size:11px;'>
    Modèle : LightGBM<br>
    Seuil  : {config['seuil']}<br>
    AUC-ROC: {config['auc_roc']}<br>
    Période: {config['train_periode']}
    </p>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Page principale — Accueil
# ─────────────────────────────────────────────

col_logo, col_titre = st.columns([1, 8])

logo_b64 = image_to_base64("./images/logo.png")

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
                   margin-bottom:2px;
                   line-height:1.2;'>
            Agence Nationale de Surveillance Épidémiologique (ANSS)
        </h1>
        <p style='color:{COLORS["dark"]};
                  font-size:1.1rem;
                  margin-top:2px;'>
            🗺️ Vue nationale — Semaine {annee}W{semaine:02d}
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Filtrer les données pour la semaine sélectionnée
df_semaine = df[
    (df["year"] == annee) &
    (df["week"] == semaine)
].copy()

# Agréger par district (Conakry regroupé)
df_semaine["district_map"] = df_semaine["district_name"].apply(
    lambda x: "Conakry" if x in communes_conakry else x
)

alert_district = df_semaine.groupby("district_map").agg(
    nb_alertes     = ("ALERT_predit", "sum"),
    nb_maladies    = ("disease", "nunique"),
    proba_max      = ("proba_alerte", "max"),
    total_lignes   = ("ALERT_predit", "count")
).reset_index()
alert_district.columns = [
    "district_name", "nb_alertes",
    "nb_maladies", "proba_max", "total_lignes"
]

# ── Métriques nationales ──
col1, col2, col3, col4 = st.columns(4)

with col1:
    nb_alertes_total = df_semaine["ALERT_predit"].sum()
    st.metric(
        "🚨 Alertes prédites",
        f"{int(nb_alertes_total)}",
        delta=None
    )

with col2:
    nb_districts_alerte = (
        alert_district["nb_alertes"] > 0
    ).sum()
    st.metric(
        "📍 Districts en alerte",
        f"{nb_districts_alerte} / 38"
    )

with col3:
    nb_maladies_alerte = df_semaine[
        df_semaine["ALERT_predit"] == 1
    ]["disease"].nunique()
    st.metric(
        "🦠 Maladies concernées",
        f"{nb_maladies_alerte}"
    )

with col4:
    proba_moy = df_semaine["proba_alerte"].mean()
    st.metric(
        "📊 Probabilité moyenne",
        f"{proba_moy:.1%}"
    )

st.markdown("---")

# ── Carte + Top districts ──
col_map, col_top = st.columns([2, 1])

with col_map:
    st.markdown("#### 🗺️ Carte des alertes par district")

    # Jointure avec geodata
    gdf_merged = gdf.merge(
        alert_district,
        on="district_name", how="left"
    )
    gdf_merged["nb_alertes"] = \
        gdf_merged["nb_alertes"].fillna(0)
    gdf_merged["proba_max"] = \
        gdf_merged["proba_max"].fillna(0)

    # Carte Plotly
    gdf_json = gdf_merged.__geo_interface__

    fig_map = px.choropleth_mapbox(
        gdf_merged,
        geojson=gdf_json,
        locations=gdf_merged.index,
        color="nb_alertes",
        color_continuous_scale=[
            [0,   "#2ECC71"],
            [0.3, "#E67E22"],
            [1,   "#E74C3C"]
        ],
        mapbox_style="carto-positron",
        zoom=5.5,
        center={"lat": 10.9, "lon": -11.5},
        opacity=0.7,
        hover_name="district_name",
        hover_data={
            "nb_alertes"  : True,
            "nb_maladies" : True,
            "proba_max"   : ":.2f"
        },
        labels={
            "nb_alertes"  : "Alertes",
            "nb_maladies" : "Maladies",
            "proba_max"   : "Proba max"
        }
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        height=450,
        coloraxis_colorbar=dict(
            title="Alertes",
            thickness=15
        )
    )
    st.plotly_chart(fig_map, use_container_width=True)

with col_top:
    st.markdown("#### 🚨 Top districts à risque")

    top_districts = alert_district[
        alert_district["nb_alertes"] > 0
    ].sort_values("nb_alertes", ascending=False).head(6)

    if len(top_districts) > 0:
        for _, row in top_districts.iterrows():
            couleur = (
                COLORS["alert"] if row["nb_alertes"] >= 3
                else COLORS["warning"] if row["nb_alertes"] >= 2
                else COLORS["normal"]
            )
            st.markdown(f"""
            <div style='
                background:{couleur}15;
                border-left:4px solid {couleur};
                padding:8px 12px;
                margin:4px 0;
                border-radius:4px;
            '>
                <b>{row['district_name']}</b><br>
                <span style='font-size:12px;'>
                    {int(row['nb_alertes'])} alerte(s) •
                    {int(row['nb_maladies'])} maladie(s) •
                    P={row['proba_max']:.2f}
                </span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success("✅ Aucune alerte cette semaine")

st.markdown("---")

# ── Alertes par maladie ──
st.markdown("#### 🦠 Alertes par maladie cette semaine")

alert_maladie = df_semaine[
    df_semaine["ALERT_predit"] == 1
].groupby("disease").agg(
    nb_alertes   = ("ALERT_predit", "sum"),
    nb_districts = ("district_name", "nunique"),
    proba_moy    = ("proba_alerte", "mean")
).reset_index().sort_values(
    "nb_alertes", ascending=True
)

if len(alert_maladie) > 0:
    fig_bar = px.bar(
        alert_maladie,
        x="nb_alertes",
        y="disease",
        orientation="h",
        color="proba_moy",
        color_continuous_scale=[
            [0, COLORS["warning"]],
            [1, COLORS["alert"]]
        ],
        labels={
            "nb_alertes"  : "Nombre d'alertes",
            "disease"     : "Maladie",
            "proba_moy"   : "Probabilité moyenne"
        },
        text="nb_alertes"
    )
    fig_bar.update_layout(
        height=350,
        margin={"t": 10},
        showlegend=False
    )
    st.plotly_chart(fig_bar, use_container_width=True)
else:
    st.success("✅ Aucune alerte cette semaine")