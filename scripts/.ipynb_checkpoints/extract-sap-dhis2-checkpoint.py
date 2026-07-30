"""
Extraction des données SAP (Système d'Alerte Précoce) depuis DHIS2
ANSS Guinée - Par district, 2018-2025
Base URL : https://surveillance.sante.gov.gn/dhis
"""

import requests
import pandas as pd
from datetime import datetime
import time
import os
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# Les access DHIS2
# ─────────────────────────────────────────────
BASE_URL = os.getenv("BASE_URL")
USERNAME = os.getenv("DHIS2_USERNAME")
PASSWORD = os.getenv("DHIS2_PASSWORD")
DATASET_UID = os.getenv("DATASET_UID")
YEARS       = list(range(2018, 2026))   # 2018 à 2025
OUTPUT_FILE = "../data/raw/sap_raw.csv"

SESSION = requests.Session()
SESSION.auth = (USERNAME, PASSWORD)
SESSION.headers.update({"Content-Type": "application/json"})


# ─────────────────────────────────────────────
# ÉTAPE 1 — Récupérer tous les data elements
#           du dataset SAP
# ─────────────────────────────────────────────
def get_data_elements(dataset_uid):
    """Récupère tous les data elements et leurs UIDs depuis le dataset."""
    url = f"{BASE_URL}/api/dataSets/{dataset_uid}.json"
    params = {
        "fields": "dataSetElements[dataElement[id,name,code]]"
    }
    print("🔍 Récupération des data elements du dataset SAP...")
    resp = SESSION.get(url, params=params)
    resp.raise_for_status()

    elements = resp.json().get("dataSetElements", [])
    data_elements = []
    for el in elements:
        de = el.get("dataElement", {})
        data_elements.append({
            "uid":  de.get("id"),
            "name": de.get("name"),
            "code": de.get("code")
        })

    print(f"   ✅ {len(data_elements)} data elements trouvés")
    return data_elements


# ─────────────────────────────────────────────
# ÉTAPE 2 — Récupérer tous les districts
#           (niveau 3 de l'hiérarchie)
# ─────────────────────────────────────────────
def get_districts():
    """Récupère tous les districts (orgUnit level 3) de Guinée."""
    url = f"{BASE_URL}/api/organisationUnits.json"
    params = {
        "level": 3,              
        "fields": "id,name,code,parent[name]",
        "paging": "false"
    }
    print("🗺️  Récupération des districts...")
    resp = SESSION.get(url, params=params)
    resp.raise_for_status()

    units = resp.json().get("organisationUnits", [])
    print(f"   ✅ {len(units)} districts trouvés")
    return units


# ─────────────────────────────────────────────
# ÉTAPE 3 — Construire les périodes hebdomadaires
#           Format DHIS2 : 2018W01 → 2025W52
# ─────────────────────────────────────────────
def build_weekly_periods(years):
    """Génère toutes les semaines épidémiologiques pour les années données."""
    periods = []
    for year in years:
        # 52 semaines (+ semaine 53 si elle existe)
        for week in range(1, 54):
            # Vérifier que la semaine existe pour cette année
            try:
                date_check = datetime.strptime(f"{year}-W{week:02d}-1", "%Y-W%W-%w")
                if date_check.year <= year:
                    periods.append(f"{year}W{week:02d}")
            except ValueError:
                break
    print(f"   ✅ {len(periods)} périodes hebdomadaires générées ({years[0]}-{years[-1]})")
    return periods


# ─────────────────────────────────────────────
# ÉTAPE 4 — Extraction principale via
#           l'endpoint /api/dataValueSets
# ─────────────────────────────────────────────
def extract_data(data_elements, districts, periods, batch_size=50):
    """
    Extrait les données SAP par district et par semaine.
    Utilise des batches pour ne pas surcharger l'API.
    """
    all_records = []
    de_uids     = [de["uid"] for de in data_elements if de["uid"]]
    de_map      = {de["uid"]: de["name"] for de in data_elements}
    district_ids = [d["id"] for d in districts]
    district_map = {d["id"]: {"name": d["name"], "region": d.get("parent", {}).get("name", "")}
                    for d in districts}

    # Découper les districts en batches
    district_batches = [district_ids[i:i+batch_size]
                        for i in range(0, len(district_ids), batch_size)]

    total = len(district_batches)
    print(f"\n📦 Extraction en {total} batches de {batch_size} districts...")

    for i, batch in enumerate(district_batches):
        print(f"   Batch {i+1}/{total}...", end=" ")

        url    = f"{BASE_URL}/api/dataValueSets.json"
        params = {
            "dataSet":            DATASET_UID,
            "orgUnit":            batch,
            "period":             periods,
            "children":           "false",
            "includeDeleted":     "false",
        }

        try:
            resp = SESSION.get(url, params=params)
            resp.raise_for_status()
            values = resp.json().get("dataValues", [])
            print(f"✅ {len(values)} valeurs reçues")

            for v in values:
                ou_id = v.get("orgUnit")
                de_id = v.get("dataElement")
                all_records.append({
                    "period":           v.get("period"),
                    "district_id":      ou_id,
                    "district_name":    district_map.get(ou_id, {}).get("name", ""),
                    "region":       district_map.get(ou_id, {}).get("region", ""),
                    "data_element_uid": de_id,
                    "data_element_name": de_map.get(de_id, de_id),
                    "category_option":  v.get("categoryOptionCombo"),
                    "value":            v.get("value"),
                    "last_updated":     v.get("lastUpdated"),
                })

        except requests.exceptions.RequestException as e:
            print(f"❌ Erreur batch {i+1}: {e}")

        # Pause pour ne pas surcharger le serveur
        time.sleep(0.5)

    return all_records


# ─────────────────────────────────────────────
# ÉTAPE 5 — Mise en forme et export
# ─────────────────────────────────────────────
def format_and_export(records):
    """Transforme les données long-format en tableau wide-format et exporte."""
    if not records:
        print("⚠️  Aucune donnée extraite.")
        return None

    df = pd.DataFrame(records)

    # Nettoyage
    df["value"]  = pd.to_numeric(df["value"], errors="coerce")
    df["year"]   = df["period"].str[:4].astype(int)
    df["week"]   = df["period"].str.extract(r"W(\d+)").astype(int)

    print(f"\n📊 Données brutes : {len(df)} lignes, {df['district_name'].nunique()} districts")
    print(f"   Période : {df['period'].min()} → {df['period'].max()}")
    print(f"   Maladies/indicateurs : {df['data_element_name'].nunique()}")

    # Pivot : une ligne par district+semaine, une colonne par indicateur
    df_wide = df.pivot_table(
        index   = ["period", "year", "week", "district_id", "district_name", "region"],
        columns = "data_element_name",
        values  = "value",
        aggfunc = "sum"
    ).reset_index()

    df_wide.columns.name = None

    # Export CSV
    df_wide.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✅ Fichier exporté : {OUTPUT_FILE}")
    print(f"   Dimensions finales : {df_wide.shape[0]} lignes x {df_wide.shape[1]} colonnes")

    # Aperçu
    print("\n📋 Aperçu des 5 premières lignes :")
    print(df_wide.head())

    # Statistiques de complétude
    completude = df_wide.notna().mean() * 100
    print("\n📈 Complétude par colonne (%) :")
    print(completude.sort_values(ascending=False).to_string())

    return df_wide


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  EXTRACTION SAP DHIS2 — ANSS Guinée")
    print(f"  Dataset : {DATASET_UID}")
    print(f"  Période : {YEARS[0]} → {YEARS[-1]}")
    print("=" * 60)

    # 1. Data elements
    data_elements = get_data_elements(DATASET_UID)

    # 2. Districts
    districts = get_districts()

    # 3. Périodes
    periods = build_weekly_periods(YEARS)

    # 4. Extraction
    records = extract_data(data_elements, districts, periods)

    # 5. Export
    df = format_and_export(records)

    print("\n✅ Extraction terminée !")