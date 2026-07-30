# streamlit/pages/02_maladies.py
# ─────────────────────────────────────────────
# ANSS Guinée — Vue par maladie
# ─────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import geopandas as gpd
import joblib
import base64

def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

st.set_page_config(
    page_title="ANSS — Maladies",
    page_icon="🦠",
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

df  = load_predictions()
gdf = load_geodata()
communes_conakry = ["Dixinn", "Kaloum", "Matam", "Matoto", "Ratoma"]

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:20px;'>
        <h2 style='color:white;'>🦠 Maladies</h2>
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
    maladies = sorted(df["disease"].unique())
    maladie  = st.selectbox(
        "🦠 Maladie",
        options=maladies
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
            🦠 Maladie : {maladie} — Semaine {annee}W{semaine:02d}
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# Filtrer les données
# ─────────────────────────────────────────────
df_maladie = df[df["disease"] == maladie].copy()

df_maladie_sem = df_maladie[
    (df_maladie["year"] == annee) &
    (df_maladie["week"] == semaine)
].copy()

# ─────────────────────────────────────────────
# Métriques
# ─────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    nb_alertes = df_maladie_sem["ALERT_predit"].sum()
    st.metric("🚨 Districts en alerte", int(nb_alertes))

with col2:
    proba_max = df_maladie_sem["proba_alerte"].max()
    st.metric("📊 Probabilité max", f"{proba_max:.1%}")

with col3:
    proba_moy = df_maladie_sem["proba_alerte"].mean()
    st.metric("📈 Probabilité moyenne", f"{proba_moy:.1%}")

st.markdown("---")

# ─────────────────────────────────────────────
# Carte + Districts à risque
# ─────────────────────────────────────────────
col_map, col_list = st.columns([2, 1])

with col_map:
    st.markdown(f"#### 🗺️ Carte — {maladie} semaine {annee}W{semaine:02d}")

    df_maladie_sem["district_map"] = df_maladie_sem[
        "district_name"
    ].apply(
        lambda x: "Conakry" if x in communes_conakry else x
    )

    alert_map = df_maladie_sem.groupby("district_map").agg(
        proba_alerte = ("proba_alerte", "max"),
        ALERT_predit = ("ALERT_predit", "max")
    ).reset_index()
    alert_map.columns = [
        "district_name", "proba_alerte", "ALERT_predit"
    ]

    gdf_merged = gdf.merge(
        alert_map, on="district_name", how="left"
    )
    gdf_merged["proba_alerte"] = \
        gdf_merged["proba_alerte"].fillna(0)

    fig_map = px.choropleth_mapbox(
        gdf_merged,
        geojson=gdf_merged.__geo_interface__,
        locations=gdf_merged.index,
        color="proba_alerte",
        color_continuous_scale=[
            [0,    "#2ECC71"],
            [0.5,  "#E67E22"],
            [0.798,"#E74C3C"],
            [1,    "#8B0000"]
        ],
        range_color=[0, 1],
        mapbox_style="carto-positron",
        zoom=5.5,
        center={"lat": 10.9, "lon": -11.5},
        opacity=0.75,
        hover_name="district_name",
        hover_data={"proba_alerte": ":.3f"},
        labels={"proba_alerte": "P(alerte)"}
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        height=450,
        coloraxis_colorbar=dict(
            title="P(alerte)",
            thickness=15,
            tickvals=[0, 0.4, 0.798, 1],
            ticktext=["0", "0.4", "Seuil 0.798", "1"]
        )
    )
    st.plotly_chart(fig_map, use_container_width=True)

with col_list:
    st.markdown("#### 📍 Districts à risque")

    districts_alert = df_maladie_sem[
        df_maladie_sem["ALERT_predit"] == 1
    ].sort_values("proba_alerte", ascending=False)

    if len(districts_alert) > 0:

        st.markdown(
            f"<p style='font-size:12px;'>"
            f"{len(districts_alert)} district(s) en alerte "
            f"<span style='color:{COLORS['alert']}; font-weight:bold;'>"
            f"— Dérouler pour voir plus...</span></p>",
            unsafe_allow_html=True
        )

        # ← Palette déroulable si > 6 districts
        with st.container(height=430):
            for _, row in districts_alert.iterrows():
                couleur = (
                    COLORS["alert"]   if row["proba_alerte"] >= 0.9
                    else COLORS["warning"] if row["proba_alerte"] >= 0.85
                    else COLORS["normal"]
                )
                st.markdown(f"""
                <div style='
                    background:{couleur}15;
                    border-left:4px solid {couleur};
                    padding:8px 12px;
                    margin:4px 0;
                    border-radius:6px;
                '>
                    <b>⚠️ {row['district_name']}</b>
                    <span style='float:right;
                                 color:{couleur};
                                 font-weight:bold;'>
                        P={row['proba_alerte']:.3f}
                    </span><br>
                    <span style='font-size:11px; color:gray;'>
                        {row['region']} — investigation recommandée
                    </span>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.success(
            f"✅ Aucun district en alerte\n"
            f"pour {maladie} cette semaine"
        )

st.markdown("---")

# ─────────────────────────────────────────────
# Évolution temporelle
# ─────────────────────────────────────────────
st.markdown(f"#### 📈 Évolution temporelle — {maladie} (2024-2025)")

df_evolution = df_maladie.groupby(
    ["year", "week"]
).agg(
    nb_alertes_predites = ("ALERT_predit", "sum"),
    proba_moy           = ("proba_alerte", "mean"),
    nb_districts        = ("district_name", "nunique")
).reset_index()

df_evolution["periode_label"] = (
    df_evolution["year"].astype(str) + "W" +
    df_evolution["week"].astype(str).str.zfill(2)
)
df_evolution = df_evolution.sort_values(["year", "week"])

fig_evo = go.Figure()

fig_evo.add_trace(go.Scatter(
    x=df_evolution["periode_label"],
    y=df_evolution["proba_moy"],
    mode="lines",
    name="Probabilité moyenne",
    line=dict(color=COLORS["primary"], width=2),
    fill="tozeroy",
    fillcolor="rgba(6, 90, 130, 0.1)"
))

fig_evo.add_trace(go.Bar(
    x=df_evolution["periode_label"],
    y=df_evolution["nb_alertes_predites"],
    name="Districts en alerte",
    marker_color=COLORS["alert"],
    opacity=0.6,
    yaxis="y2"
))

fig_evo.add_hline(
    y=0.798,
    line_dash="dash",
    line_color="gray",
    annotation_text="Seuil 0.798",
    annotation_position="right"
)

fig_evo.update_layout(
    height=320,
    margin={"t": 10},
    xaxis=dict(tickangle=45, nticks=20),
    yaxis=dict(
        title="Probabilité moyenne",
        range=[0, 1]
    ),
    yaxis2=dict(
        title="Districts en alerte",
        overlaying="y",
        side="right"
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02
    ),
    barmode="group"
)
st.plotly_chart(fig_evo, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────
# Heatmap district × semaine
# ─────────────────────────────────────────────
st.markdown(
    f"#### 🗓️ Heatmap alertes — {maladie} "
    f"par district et semaine"
)

df_heat = df_maladie.copy()
df_heat["periode_label"] = (
    df_heat["year"].astype(str) + "W" +
    df_heat["week"].astype(str).str.zfill(2)
)

pivot_heat = df_heat.pivot_table(
    index="district_name",
    columns="periode_label",
    values="proba_alerte",
    aggfunc="max"
).fillna(0)

fig_heat = px.imshow(
    pivot_heat,
    color_continuous_scale=[
        [0,    "#2ECC71"],
        [0.5,  "#E67E22"],
        [0.798,"#E74C3C"],
        [1,    "#8B0000"]
    ],
    aspect="auto",
    labels={"color": "P(alerte)"},
    zmin=0, zmax=1
)
fig_heat.update_layout(
    height=500,
    margin={"t": 10},
    xaxis=dict(tickangle=45, nticks=20)
)
st.plotly_chart(fig_heat, use_container_width=True)