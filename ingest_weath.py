import os
import requests
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL") #récupération de l'URL de la BDD

def get_connection():
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL est introuvable dans le fichier .env")
    return psycopg2.connect(DATABASE_URL)

def get_or_create_city(conn, name, country, lat, lon):
    with conn.cursor() as cur:
        #insère directement dans la BDD supabase grâce à conn qui est le "lien" vers le BDD
        cur.execute("""
            INSERT INTO cities (name, country, latitude, longitude)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (latitude, longitude)
            DO UPDATE SET name = EXCLUDED.name
            RETURNING id;
        """, (name, country, lat, lon))
        city_id = cur.fetchone()[0]
    conn.commit()
    return city_id

def fetch_open_meteo(lat, lon, start_date, end_date, is_archive=True):
    #interroge Open-Meteo
    base_url = (
        "https://archive-api.open-meteo.com/v1/archive"
        if is_archive
        else "https://api.open-meteo.com/v1/forecast"
    )

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "surface_pressure",
            "precipitation",
            "cloud_cover",
            "uv_index",
        ],
        "timezone": "Europe/Paris",
    }

    response = requests.get(base_url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()["hourly"]

def insert_observations(conn, city_id, hourly_data, data_source):
    times = hourly_data["time"]
    rows = []

    for i in range(len(times)):
        rows.append((
            city_id,
            times[i],
            hourly_data["temperature_2m"][i],
            hourly_data["relative_humidity_2m"][i],
            hourly_data["wind_speed_10m"][i],
            hourly_data["surface_pressure"][i],
            hourly_data["precipitation"][i],
            hourly_data["cloud_cover"][i],
            hourly_data["uv_index"][i],
            data_source,
        ))
    #pareil que pour les villes
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO weather_observations (
                city_id, observed_at, temperature_2m, relative_humidity_2m,
                wind_speed_10m, surface_pressure, precipitation, cloud_cover,
                uv_index, data_source
            )
            VALUES %s
            ON CONFLICT (city_id, observed_at) DO NOTHING;
        """, rows)
    conn.commit()
    print(f"{len(rows)} lignes traitées pour la source '{data_source}'.")

def refresh_city_if_needed(conn, city_id, lat, lon, max_age_hours=1):
    """Rafraîchit les données temps réel d'une ville si la dernière mise à jour date de plus d'une heure."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT MAX(fetched_at)
            FROM weather_observations
            WHERE city_id = %s AND data_source = 'api_realtime';
        """, (city_id,))
        last_fetched = cur.fetchone()[0]

    now = datetime.now(timezone.utc)
    if last_fetched is None or (now - last_fetched) > timedelta(hours=max_age_hours):
        print(f"Données obsolètes (ou absentes) pour city_id={city_id}. Rafraîchissement en cours...")
        today = datetime.now().strftime("%Y-%m-%d")
        rt_data = fetch_open_meteo(lat, lon, today, today, is_archive=False)
        insert_observations(conn, city_id, rt_data, "api_realtime")
        return True
    else:
        print(f"Données encore fraîches pour city_id={city_id} (dernière màj : {last_fetched}).")
        return False

if __name__ == "__main__":
    # Liste de villes avec des climats variés
    cities_to_ingest = [
        ("Laon", "France", 49.5639, 3.6247),
        ("Paris", "France", 48.8566, 2.3522),
        ("Brest", "France", 48.3904, -4.4861),
        ("Marseille", "France", 43.2965, 5.3698),
        ("Nice", "France", 43.7102, 7.2620),
        ("Chamonix", "France", 45.9237, 6.8694),
        ("Strasbourg", "France", 48.5734, 7.7521),
        ("Bordeaux", "France", 44.8378, -0.5792),
        ("Lille", "France", 50.6292, 3.0573),
        ("Toulouse", "France", 43.6047, 1.4442),
    ]

    conn = None
    try:
        conn = get_connection()
        print("Connexion à Supabase réussie")

        end_hist = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d")
        start_hist = (datetime.now() - timedelta(days=62)).strftime("%Y-%m-%d")
        today = datetime.now().strftime("%Y-%m-%d")

        for name, country, lat, lon in cities_to_ingest:
            print(f"\n--- Traitement de {name} ---")
            city_id = get_or_create_city(conn, name, country, lat, lon)
            print(f"Ville prête en base : {name} (id = {city_id})")

            # Historique sur les 60 derniers jours
            hist_data = fetch_open_meteo(lat, lon, start_hist, end_hist, is_archive=True)
            insert_observations(conn, city_id, hist_data, "historical")

            # Temps réel / aujourd'hui
            refresh_city_if_needed(conn, city_id, lat, lon, max_age_hours=1)

    except Exception as e:
        print(f"Erreur : {e}")
    finally:
        if conn:
            conn.close()