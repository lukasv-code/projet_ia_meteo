import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import requests

from ingest_weath import get_connection, refresh_city_if_needed

app = FastAPI(
    title="MeteoScore API",
    description="API de prédiction de score d'activité selon la météo en temps réel.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement du modèle IA au démarrage du serveur (en mémoire pour être ultra rapide)
artefact = joblib.load("meteoscore_model.joblib")
modele = artefact["model"]
nom_modele = artefact["model_name"]
features_attendues = artefact["features"]

ACTIVITES_VALIDES = ["running", "cycling", "bbq", "astronomy"]


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Bienvenue sur l'API MeteoScore !",
        "model_loaded": nom_modele,
        "docs_url": "/docs",
    }


@app.get("/cities")
def list_cities():
    """Renvoie la liste des villes disponibles dans Supabase."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, name, country, latitude, longitude FROM cities ORDER BY name;")
            rows = cur.fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "country": r[2],
                "latitude": float(r[3]),
                "longitude": float(r[4]),
            }
            for r in rows
        ]
    finally:
        conn.close()

@app.post("/cities")
def add_city(name: str = Query(..., description="Nom de la ville à ajouter")):
    """Recherche une ville via Open-Meteo Geocoding et l'ajoute dans Supabase."""
    nom_recherche = name.strip()
    if len(nom_recherche) < 2:
        raise HTTPException(status_code=400, detail="Nom de ville trop court.")

    # 1. Géocodage gratuit via Open-Meteo
    geo_res = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": nom_recherche, "count": 1, "language": "fr", "format": "json"},
        timeout=10,
    )
    geo_data = geo_res.json()

    if not geo_data.get("results"):
        raise HTTPException(status_code=404, detail=f"Ville '{nom_recherche}' introuvable.")

    result = geo_data["results"][0]
    city_name = result["name"]
    country = result.get("country", "Inconnu")
    lat = float(result["latitude"])
    lon = float(result["longitude"])

    # 2. Insertion dans Supabase (évite les doublons)
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, name, country, latitude, longitude FROM cities WHERE LOWER(name) = LOWER(%s) LIMIT 1;",
                (city_name,),
            )
            existing = cur.fetchone()
            if existing:
                return {
                    "id": existing[0],
                    "name": existing[1],
                    "country": existing[2],
                    "latitude": float(existing[3]),
                    "longitude": float(existing[4]),
                    "already_exists": True,
                }

            cur.execute(
                """
                INSERT INTO cities (name, country, latitude, longitude)
                VALUES (%s, %s, %s, %s)
                RETURNING id, name, country, latitude, longitude;
                """,
                (city_name, country, lat, lon),
            )
            row = cur.fetchone()
        conn.commit()

        return {
            "id": row[0],
            "name": row[1],
            "country": row[2],
            "latitude": float(row[3]),
            "longitude": float(row[4]),
            "already_exists": False,
        }
    finally:
        conn.close()


@app.get("/predict")
def predict(
    city: str = Query(..., description="Nom de la ville (ex: Paris, Laon, Marseille)"),
    activity: str = Query(..., description="Activité : running, cycling, bbq ou astronomy"),
):
    """Calcule un score (0-100) pour une ville et une activité données."""
    activite = activity.lower().strip()
    if activite not in ACTIVITES_VALIDES:
        raise HTTPException(
            status_code=400,
            detail=f"Activité invalide. Choisis parmi : {', '.join(ACTIVITES_VALIDES)}",
        )

    conn = get_connection()
    try:
        # 1. Récupérer la ville dans Supabase
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, name, latitude, longitude FROM cities WHERE LOWER(name) = LOWER(%s) LIMIT 1;",
                (city.strip(),),
            )
            ville = cur.fetchone()

        if not ville:
            raise HTTPException(
                status_code=404,
                detail=f"Ville '{city}' introuvable en base. Utilise /cities pour voir la liste.",
            )

        city_id, city_name, lat, lon = ville

        # 2. Rafraîchir les données météo si elles datent de plus d'une heure
        refresh_city_if_needed(conn, city_id, float(lat), float(lon), max_age_hours=1)

        # 3. Récupérer l'observation météo la plus récente
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    observed_at,
                    temperature_2m,
                    relative_humidity_2m,
                    wind_speed_10m,
                    surface_pressure,
                    precipitation,
                    cloud_cover,
                    uv_index
                FROM weather_observations
                WHERE city_id = %s
                ORDER BY observed_at DESC
                LIMIT 1;
                """,
                (city_id,),
            )
            obs = cur.fetchone()

        if not obs:
            raise HTTPException(status_code=404, detail="Aucune donnée météo trouvée pour cette ville.")

        observed_at, temp, hum, vent, pression, pluie, nuages, uv = obs
        uv = 0.0 if uv is None else float(uv)
        heure = observed_at.hour

        # 4. Construire la ligne d'entrée exactement au format attendu par le modèle
        entree = {
            "temperature_2m": float(temp),
            "relative_humidity_2m": float(hum),
            "wind_speed_10m": float(vent),
            "surface_pressure": float(pression),
            "precipitation": float(pluie),
            "cloud_cover": float(nuages),
            "uv_index": uv,
            "hour_sin": float(np.sin(2 * np.pi * heure / 24)),
            "hour_cos": float(np.cos(2 * np.pi * heure / 24)),
        }
        for act in ACTIVITES_VALIDES:
            entree[f"activity_{act}"] = 1 if act == activite else 0

        X_pred = pd.DataFrame([entree])[features_attendues]

        # 5. Prédiction du score
        score_brut = float(modele.predict(X_pred)[0])
        score_final = round(float(np.clip(score_brut, 0, 100)), 1)

        return {
            "city": city_name,
            "activity": activite,
            "score": score_final,
            "model_used": nom_modele,
            "observed_at": observed_at.isoformat(),
            "weather": {
                "temperature_2m": float(temp),
                "relative_humidity_2m": float(hum),
                "wind_speed_10m": float(vent),
                "surface_pressure": float(pression),
                "precipitation": float(pluie),
                "cloud_cover": float(nuages),
                "uv_index": uv,
            },
        }
    finally:
        conn.close()