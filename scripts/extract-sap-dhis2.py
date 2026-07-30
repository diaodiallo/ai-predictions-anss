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
YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
OUTPUT_FILE = f"data/raw/sap_raw_v2.csv"
DATA_ELEMENTS_TO_KEEP = [
    "JYExgJjN16b", "NKAHrezyuLA", "U4ESs4oVHYK", "PeYU4u1Do1o",
    "m3PhTDGuCkk", "g29RDWlBf54", "W9GdWqBGWPh", "LRXJ2Sh29Uq",
    "y5tTg9tBrqp", "ZQuBhvrIk6h", "rl7eRXyHdpr", "Y8jG8yXBM6P",
    "XsC8xd3t09U", "DvFTYRhs9Kf", "kIbUkH6qzQL", "R6T8ev1comQ",
    "X7OPx32lX7Z", "PHSwPQPIlTw", "ksG0XUwk61Z", "rog9rVv3YJ3",
    "S0Qx4m6CUc3", "hXbGl7XqsSc", "ObyzgVDuhVX", "RnYw7jEKARu",
    "sxCzaLjYrFx", "I2Mv1TDa0Rs", "yGM2YAXD02B", "NrmWqZPI6AN",
    "McSZ9R7RYFz", "iOFYXE3KQpD", "ygkegCAgtyB", "DIeU39FVp7P",
    "iULxUd3JztK", "hkm6I0D9oC6", "Mjg3LguKRKG", "Emi82NedadE",
    "jfKnCqbXAye", "Bs7hjE2wvaH", "VqW2G0gm9vK", "JO1Sm7JziLj",
    "KR9TIkjXYXy", "afXg0bqCxNv", "OcjH1TSd0X9", "Rd9fNb12xcl",
    "zgk5bFHLsoN", "weoXZgm5UC0", "fNAHm5v6oi2", "lGAmtgexhhF",
    "lGcZeNf93Sa", "cCVDlWUe2QV", "VbSh6PmZ4gr", "QcXRq5lJWXE",
    "HKw6sg1WWia", "DsfraPnelWf", "MyQq6f5lk7a", "ufjlGoZh3xg",
    "pgkCqQIKvbY", "TTlz54eXtON", "inYc94ndSxd", "bx0grPD9VpF",
    "UKUTx82TIyw", "wddPFJmRNyX", "SDL6EzrwPhl", "XrawjeQglbi",
    "h7ONVjsoKTK", "gRkPRHgHEM8", "nmp6blb11Td", "aM3S5rDe0Xt",
    "xwVZGQL9ziw", "WupzoVRXSPK", "ZrxbIJdDGsC", "phH3cY6vx8R",
    "uKSTqXulmNn", "gC5q23l7AH7", "qOz67v01Lo4", "yqgqGBC9TwI",
    "Wm8eeIXG4dZ", "mCqds39zM18", "zvNol76bqte", "w2TXY5hmz1u",
    "xkIjunklfzN", "JGPS8HJPA2E", "elqvXcl1M3U", "kBpHGg26nYC",
    "KK6izleC9Ar", "aDC0NwbfIMQ", "btq541LZaOV", "teShyxpQax6",
    "iKeSO8deF9A", "SURbwZlFkKo", "QjxMzUObsm1", "UL4yP3rK4lO",
    "clMOTJK5ccF", "MSABGKOxb50", "wVG2XXq6J4T", "K9M8DZcoaFO",
    "ePJMqm5k6Vo", "GhwB9YyUjUh", "AUz9MzMLEpr", "OSoiXIDClbe",
    "z91tQpLFQI0", "T9c54GqKZpb", "ATTGDRWVLae"
]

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
        # Filtrer uniquement les éléments utiles en excluant les champs grilles
        if de.get("id") in DATA_ELEMENTS_TO_KEEP:
            data_elements.append({
                "uid":  de.get("id"),
                "name": de.get("name"),
                "code": de.get("code")
            })

    print(f"   ✅ {len(data_elements)} data elements retenu")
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
    print(f"   ✅ {len(units)} districs recuperes")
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
    print(f"   ✅ {len(periods)} périodes hebdomadaires générées (2018 - 2025)")
    return periods


# ─────────────────────────────────────────────
# ÉTAPE 4 — Extraction principale via
#           l'endpoint /api/analytics
# ─────────────────────────────────────────────
def extract_data(data_elements, districts, periods):
    all_records = []
    de_uids     = [de["uid"] for de in data_elements if de["uid"]]
    de_map      = {de["uid"]: de["name"] for de in data_elements}
    district_ids = [d["id"] for d in districts]
    district_map = {d["id"]: {"name": d["name"], "region": d.get("parent", {}).get("name", "")}
                    for d in districts}

    # Découper les data elements en batches de 50
    de_batches = [de_uids[i:i+20] for i in range(0, len(de_uids), 20)]

    for i, de_batch in enumerate(de_batches):
        print(f"   Batch {i+1}/{len(de_batches)}...", end=" ")

        url    = f"{BASE_URL}/api/analytics.json"
        params = {
            "dimension": [
                f"dx:{';'.join(de_batch)}",
                f"pe:{';'.join(periods)}",
                f"ou:{';'.join(district_ids)}"
            ],
            "displayProperty": "NAME",
            "skipMeta":        "false",
            "paging":          "false"
        }

        try:
            resp = SESSION.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

            rows    = data.get("rows", [])
            headers = [h["name"] for h in data.get("headers", [])]

            print(f"✅ {len(rows)} valeurs reçues")

            for row in rows:
                row_dict = dict(zip(headers, row))
                ou_id    = row_dict.get("ou")
                de_id    = row_dict.get("dx")

                all_records.append({
                    "period":            row_dict.get("pe"),
                    "district_id":       ou_id,
                    "district_name":     district_map.get(ou_id, {}).get("name", ""),
                    "region":            district_map.get(ou_id, {}).get("region", ""),
                    "data_element_uid":  de_id,
                    "data_element_name": de_map.get(de_id, de_id),
                    "value":             row_dict.get("value"),
                })

        except requests.exceptions.RequestException as e:
            print(f"❌ Erreur batch {i+1}: {e}")

        time.sleep(0.5)

    return all_records


# ─────────────────────────────────────────────
# ÉTAPE 5 — Mise en forme et export
# ─────────────────────────────────────────────
def format_and_export(records):
    """Exporte les données en format long — le pivot se fera dans le notebook EDA."""
    if not records:
        print("⚠️  Aucune donnée extraite.")
        return None

    df = pd.DataFrame(records)

    # Nettoyage
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["year"]  = df["period"].str[:4].astype(int)
    df["week"]  = df["period"].str.extract(r"W(\d+)").astype(int)

    # Tri
    df.sort_values(["district_id", "period", "data_element_name"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"\n📊 Données brutes : {len(df)} lignes")
    print(f"   Districts       : {df['district_name'].nunique()}")
    print(f"   Region       : {df['region'].nunique()}")
    print(f"   Période         : {df['period'].min()} → {df['period'].max()}")
    print(f"   Data elements   : {df['data_element_name'].nunique()}")

    # Export CSV format long
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✅ Fichier exporté : {OUTPUT_FILE}")
    print(f"   Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")

    print("\n📋 Aperçu :")
    print(df.head(10))

    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  EXTRACTION SAP DHIS2 — ANSS Guinée")
    print(f"  Dataset : {DATASET_UID}")
    print(f"  Période : 2018 - 2025")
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