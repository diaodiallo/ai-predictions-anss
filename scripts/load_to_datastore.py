#!/usr/bin/env python3
# scripts/load_to_datastore.py
# ─────────────────────────────────────────────
# SAP-AI — ANSS Guinée
# Charge les prédictions, le model_config et les
# valeurs SHAP dans le DHIS2 Datastore
# (namespace : sap-ai).
#
# À exécuter une seule fois avant le développement
# du frontend, pour créer toutes les clés.
#
# Dépendances : pandas, numpy, joblib, requests
#   pip install pandas numpy joblib requests
#
# Variables d'environnement requises :
#   DHIS2_BASE_URL   ex. https://play.im.dhis2.org/stable-2-41-8-2
#   DHIS2_USERNAME   ex. admin
#   DHIS2_PASSWORD   ex. district
#
# Usage :
#   export DHIS2_BASE_URL=https://play.im.dhis2.org/stable-2-41-8-2
#   export DHIS2_USERNAME=admin
#   export DHIS2_PASSWORD=district
#   python scripts/load_to_datastore.py
# ─────────────────────────────────────────────

import os
import sys
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import requests

# ─────────────────────────────────────────────
# Constantes
# ─────────────────────────────────────────────
NAMESPACE = "sap-ai"

# Colonnes de prédiction exposées au frontend
PREDICTION_COLUMNS = [
    "year",
    "week",
    "district_name",
    "region",
    "disease",
    "proba_alerte",
    "ALERT_predit",
    "ALERT_reel",
]

# Chemins relatifs à l'emplacement du script
#   ai-predictions-anss/scripts/load_to_datastore.py
#   ai-predictions-anss/data/predictions/predictions_test.csv
#   ai-predictions-anss/models/{model_config,shap_values_full}.pkl
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

PREDICTIONS_CSV = PROJECT_ROOT / "data" / "predictions" / "predictions_test.csv"
MODEL_CONFIG_PKL = PROJECT_ROOT / "models" / "model_config.pkl"
SHAP_VALUES_PKL = PROJECT_ROOT / "models" / "shap_values_full.pkl"


# ─────────────────────────────────────────────
# Utilitaires
# ─────────────────────────────────────────────
def env_config():
    """Lit l'URL et les identifiants DHIS2 depuis l'environnement."""
    base_url = os.environ.get("DHIS2_BASE_URL")
    username = os.environ.get("DHIS2_USERNAME")
    password = os.environ.get("DHIS2_PASSWORD")

    missing = [
        name
        for name, value in (
            ("DHIS2_BASE_URL", base_url),
            ("DHIS2_USERNAME", username),
            ("DHIS2_PASSWORD", password),
        )
        if not value
    ]
    if missing:
        sys.exit(
            "❌ Variables d'environnement manquantes : "
            + ", ".join(missing)
        )

    return base_url.rstrip("/"), username, password


def to_native(value):
    """Convertit les types numpy/pandas en types JSON natifs."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        # JSON ne supporte pas NaN / Infinity
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, np.ndarray):
        return [to_native(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def week_key(prefix, year, week):
    """Construit une clé du type 'predictions_2025W22' (semaine zéro-paddée)."""
    return f"{prefix}_{int(year)}W{int(week):02d}"


def post_key(session, base_url, key, payload):
    """
    Écrit une clé dans le Datastore.

    POST crée la clé ; si elle existe déjà (409),
    on bascule sur PUT pour la mettre à jour.
    Retourne True en cas de succès.
    """
    url = f"{base_url}/api/dataStore/{NAMESPACE}/{key}"
    headers = {"Content-Type": "application/json"}
    body = json.dumps(payload)

    resp = session.post(url, data=body, headers=headers)
    if resp.status_code == 409:
        resp = session.put(url, data=body, headers=headers)

    if resp.status_code in (200, 201):
        return True

    print(
        f"   ⚠️  Échec {key} → HTTP {resp.status_code} : "
        f"{resp.text[:200]}"
    )
    return False


# ─────────────────────────────────────────────
# Chargement des données
# ─────────────────────────────────────────────
def load_inputs():
    for path in (PREDICTIONS_CSV, MODEL_CONFIG_PKL, SHAP_VALUES_PKL):
        if not path.exists():
            sys.exit(f"❌ Fichier introuvable : {path}")

    print(f"📂 Lecture des prédictions  : {PREDICTIONS_CSV}")
    df = pd.read_csv(PREDICTIONS_CSV, encoding="utf-8-sig")

    print(f"📂 Lecture du model_config  : {MODEL_CONFIG_PKL}")
    config = joblib.load(MODEL_CONFIG_PKL)

    print(f"📂 Lecture des valeurs SHAP : {SHAP_VALUES_PKL}")
    shap_vals = np.asarray(joblib.load(SHAP_VALUES_PKL))

    # Vérification d'alignement : ligne i du CSV ↔ shap_vals[i]
    if shap_vals.shape[0] != len(df):
        sys.exit(
            f"❌ Désalignement SHAP/prédictions : "
            f"{shap_vals.shape[0]} lignes SHAP vs {len(df)} prédictions"
        )

    features = list(config["features"])
    if shap_vals.shape[1] != len(features):
        sys.exit(
            f"❌ Désalignement features/SHAP : "
            f"{shap_vals.shape[1]} colonnes SHAP vs {len(features)} features"
        )

    print(
        f"   ✓ {len(df):,} prédictions • "
        f"SHAP {shap_vals.shape} • {len(features)} features"
    )
    return df, config, shap_vals, features


# ─────────────────────────────────────────────
# Construction des payloads
# ─────────────────────────────────────────────
def build_config_payload(config, shap_vals, features):
    """Sérialise le model_config en JSON natif
       + ajoute shap_importance précalculé."""
    payload = {}
    for k, v in config.items():
        if isinstance(v, list):
            payload[k] = [to_native(x) for x in v]
        else:
            payload[k] = to_native(v)

    # ── Importance globale SHAP ──────────────
    # mean(|shap|) par feature sur toutes les
    # observations → précalculé ici une fois
    # pour éviter 100+ requêtes dans le frontend
    shap_mean = np.abs(shap_vals).mean(axis=0)
    payload["shap_importance"] = {
        feat: to_native(shap_mean[j])
        for j, feat in enumerate(features)
    }

    return payload


def build_prediction_payloads(df):
    """Regroupe les prédictions par (year, week) → liste d'enregistrements."""
    sub = df[PREDICTION_COLUMNS].copy()
    payloads = {}
    for (year, week), group in sub.groupby(["year", "week"], sort=True):
        records = []
        for _, row in group.iterrows():
            records.append(
                {col: to_native(row[col]) for col in PREDICTION_COLUMNS}
            )
        payloads[week_key("predictions", year, week)] = records
    return payloads


def build_shap_payloads(df, shap_vals, features):
    """
    Regroupe les valeurs SHAP par (year, week).

    Chaque enregistrement :
      { district_name, disease, shap_values: {feature: valeur} }
    L'ordre des lignes du CSV correspond à celui de shap_vals.
    """
    payloads = {}
    # Position entière (0..n-1) alignée avec shap_vals
    grouper = df.assign(_pos=np.arange(len(df))).groupby(
        ["year", "week"], sort=True
    )

    for (year, week), group in grouper:
        records = []
        for _, row in group.iterrows():
            obs = shap_vals[int(row["_pos"])]
            shap_dict = {
                feat: to_native(obs[j]) for j, feat in enumerate(features)
            }
            records.append(
                {
                    "district_name": to_native(row["district_name"]),
                    "disease": to_native(row["disease"]),
                    "shap_values": shap_dict,
                }
            )
        payloads[week_key("shap", year, week)] = records
    return payloads


# ─────────────────────────────────────────────
# Programme principal
# ─────────────────────────────────────────────
def main():
    base_url, username, password = env_config()
    df, config, shap_vals, features = load_inputs()

    session = requests.Session()
    session.auth = (username, password)

    print(f"\n🌐 Cible DHIS2 : {base_url}  (namespace : {NAMESPACE})\n")

    ok = 0
    fail = 0

    # 1) model_config ─────────────────────────
    print("📤 model_config")
    if post_key(session, base_url, "model_config", build_config_payload(config, shap_vals, features)):
        print("   ✓ model_config")
        ok += 1
    else:
        fail += 1

    # 2) predictions_{year}W{week} ────────────
    pred_payloads = build_prediction_payloads(df)
    print(f"\n📤 Prédictions — {len(pred_payloads)} semaine(s)")
    for key in sorted(pred_payloads):
        records = pred_payloads[key]
        if post_key(session, base_url, key, records):
            print(f"   ✓ {key}  ({len(records)} enregistrements)")
            ok += 1
        else:
            fail += 1

    # 3) shap_{year}W{week} ───────────────────
    shap_payloads = build_shap_payloads(df, shap_vals, features)
    print(f"\n📤 SHAP — {len(shap_payloads)} semaine(s)")
    for key in sorted(shap_payloads):
        records = shap_payloads[key]
        if post_key(session, base_url, key, records):
            print(f"   ✓ {key}  ({len(records)} enregistrements)")
            ok += 1
        else:
            fail += 1

    # Bilan ───────────────────────────────────
    print(f"\n✅ Terminé : {ok} clé(s) écrite(s), {fail} échec(s).")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
