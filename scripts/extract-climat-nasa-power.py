"""
Extraction des données climatiques NASA POWER par district guinéen
ANSS Guinée — Projet IA Surveillance Épidémique
Paramètres : Précipitations, Température, Humidité
Période    : 2018 - 2025
"""

import requests
import pandas as pd
import geopandas as gpd
import time
import os
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
PARAMETERS     = "PRECTOTCORR,T2M,RH2M"
COMMUNITY      = "ag"
START_YEAR     = "2018"
END_YEAR       = "2025"

GADM_FILE      = "data/raw/gadm41_GIN_2.json"
OUTPUT_FILE    = "data/raw/climat_raw.csv"


# ─────────────────────────────────────────────
# ÉTAPE 1 — Charger les districts depuis GADM
# ─────────────────────────────────────────────
def load_districts(gadm_file):
    """
    Charge les districts guinéens depuis le fichier GADM.
    Extrait le centroïde de chaque district pour obtenir
    les coordonnées GPS à envoyer à NASA POWER.
    """
    print("🗺️  Chargement des districts depuis GADM...")

    gdf = gpd.read_file(gadm_file)

    # Afficher les colonnes disponibles pour vérification
    print(f"   Colonnes disponibles : {list(gdf.columns)}")
    print(f"   Nombre de districts  : {len(gdf)}")

    # Calculer le centroïde de chaque district
    gdf["longitude"] = gdf.geometry.centroid.x
    gdf["latitude"]  = gdf.geometry.centroid.y

    # Garder uniquement les colonnes utiles
    # Ajuste les noms de colonnes selon ce que tu vois dans l'affichage
    districts = gdf[["GID_2", "NAME_2", "NAME_1",
                      "longitude", "latitude"]].copy()

    districts.columns = ["district_id", "district_name",
                         "region", "longitude", "latitude"]

    print(f"   ✅ {len(districts)} districts chargés")
    return districts


# ─────────────────────────────────────────────
# ÉTAPE 2 — Appel NASA POWER pour un district
# ─────────────────────────────────────────────
def fetch_climate_for_district(district_id, district_name,
                                latitude, longitude):
    """
    Récupère les données climatiques mensuelles NASA POWER
    pour un district donné via ses coordonnées GPS.
    """
    params = {
        "parameters": PARAMETERS,
        "community":  COMMUNITY,
        "longitude":  round(longitude, 4),
        "latitude":   round(latitude, 4),
        "format":     "JSON",
        "start":      START_YEAR,
        "end":        END_YEAR,
    }

    try:
        resp = requests.get(NASA_POWER_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        # Extraire les paramètres climatiques
        params_data = data["properties"]["parameter"]
        records     = []

        # Itérer sur chaque mois disponible
        # Exclure le mois 13 (moyenne annuelle NASA POWER)
        for period, value in params_data["T2M"].items():
            mois = int(period[4:])       # ex: "202401" → 1
            if mois == 13:
                continue                 # ← exclure la moyenne annuelle

            annee = int(period[:4])      # ex: "202401" → 2024

            records.append({
                "district_id":   district_id,
                "district_name": district_name,
                "annee":         annee,
                "mois":          mois,
                "periode":       period,  # ex: "202401"
                "longitude":     longitude,
                "latitude":      latitude,
                "precipitation": params_data["PRECTOTCORR"].get(period, None),
                "temperature":   params_data["T2M"].get(period, None),
                "humidite":      params_data["RH2M"].get(period, None),
            })

        return records

    except requests.exceptions.Timeout:
        print(f"   ⏱️  Timeout pour {district_name} — on continue")
        return []
    except requests.exceptions.RequestException as e:
        print(f"   ❌ Erreur pour {district_name} : {e}")
        return []


# ─────────────────────────────────────────────
# ÉTAPE 3 — Extraction pour tous les districts
# ─────────────────────────────────────────────
def extract_all_districts(districts):
    """
    Boucle sur tous les districts et collecte
    les données climatiques NASA POWER.
    """
    all_records = []
    total       = len(districts)

    print(f"\n🌦️  Extraction climatique pour {total} districts...")
    print(f"   Période : {START_YEAR} → {END_YEAR}")
    print(f"   Paramètres : {PARAMETERS}\n")

    for i, row in districts.iterrows():
        print(f"   [{i+1}/{total}] {row['district_name']}...", end=" ")

        records = fetch_climate_for_district(
            district_id   = row["district_id"],
            district_name = row["district_name"],
            latitude      = row["latitude"],
            longitude     = row["longitude"],
        )

        if records:
            all_records.extend(records)
            print(f"✅ {len(records)} mois récupérés")
        else:
            print("⚠️  Aucune donnée")

        # Pause entre chaque requête pour respecter les limites NASA POWER
        time.sleep(0.3)

    return all_records


# ─────────────────────────────────────────────
# ÉTAPE 4 — Nettoyage et export CSV
# ─────────────────────────────────────────────
def clean_and_export(records):
    """
    Nettoie les données et exporte en CSV.
    """
    if not records:
        print("⚠️  Aucune donnée extraite.")
        return None

    df = pd.DataFrame(records)

    # Remplacer les valeurs manquantes NASA POWER (-999)
    df.replace(-999.0, None, inplace=True)

    # Trier par district et période
    df.sort_values(["district_id", "periode"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Statistiques
    print(f"\n📊 Données extraites :")
    print(f"   Lignes         : {len(df)}")
    print(f"   Districts      : {df['district_name'].nunique()}")
    print(f"   Période        : {df['periode'].min()} → {df['periode'].max()}")
    print(f"   Valeurs manq.  : {df.isnull().sum().sum()}")

    print(f"\n📋 Aperçu :")
    print(df.head(10).to_string())

    # Export CSV
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✅ Fichier exporté : {OUTPUT_FILE}")

    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  EXTRACTION CLIMATIQUE NASA POWER — ANSS Guinée")
    print(f"  Paramètres : {PARAMETERS}")
    print(f"  Période    : {START_YEAR} → {END_YEAR}")
    print("=" * 60)

    # 1. Charger les districts depuis GADM
    districts = load_districts(GADM_FILE)

    # 2. Extraire les données climatiques
    records = extract_all_districts(districts)

    # 3. Nettoyer et exporter
    df = clean_and_export(records)

    print("\n✅ Extraction climatique terminée !")