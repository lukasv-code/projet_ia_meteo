import os
import pandas as pd
import psycopg2
from dotenv import load_dotenv
import numpy as np

#imports pour les entrainements
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL") #récupération de l'URL de la BDD

ACTIVITES = ["running", "cycling", "bbq", "astronomy"]

def recuperer_donnees_meteo():
    
    requete = """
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
        WHERE data_source = 'historical';
    """
    conn = psycopg2.connect(DATABASE_URL)
    try:
        df = pd.read_sql_query(requete, conn)
    finally:
        conn.close()
    return df

def calculer_score_reference(row, activite):
    """Calcule un score métier (0-100) selon l'activité et la météo."""
    temp = row["temperature_2m"]
    hum = row["relative_humidity_2m"]
    vent = row["wind_speed_10m"]
    pluie = row["precipitation"]
    nuages = row["cloud_cover"]
    uv = row["uv_index"]
    heure = row["hour"]

    score = 100.0

    if activite == "running":
        # Température idéale : environ 15°C
        score -= abs(temp - 15) * 2.5
        score -= pluie * 15
        score -= max(0, vent - 15) * 1.2
        score -= max(0, hum - 75) * 0.4
        score -= max(0, uv - 5) * 4

    elif activite == "cycling":
        # Température idéale : environ 18°C, très sensible au vent et à la pluie
        score -= abs(temp - 18) * 2.2
        score -= pluie * 20
        score -= max(0, vent - 10) * 2.2
        score -= max(0, uv - 6) * 3

    elif activite == "bbq":
        # Idéal : > 20°C, sec, peu de vent, entre 11h et 21h
        score -= max(0, 22 - temp) * 3.5
        score -= max(0, temp - 32) * 2.0
        score -= pluie * 30
        score -= max(0, vent - 12) * 2.0
        if heure < 11 or heure > 21:
            score -= 40

    elif activite == "astronomy":
        # Idéal : la nuit (22h-5h), ciel dégagé, pas de pluie, faible humidité
        est_nuit = (heure >= 22 or heure <= 5)
        if not est_nuit:
            score -= 70
        score -= nuages * 0.9
        score -= pluie * 25
        score -= max(0, hum - 70) * 0.5
        score -= max(0, vent - 20) * 1.0

    # Ajout d'un léger bruit gaussien pour éviter un apprentissage trop rigide
    score += np.random.normal(0, 2.5)
    return float(np.clip(score, 0, 100))

def preparer_dataset(df):
    """Nettoie les données, ajoute les features cycliques et duplique pour chaque activité."""
    df = df.copy()
    df["uv_index"] = df["uv_index"].fillna(0.0)
    df = df.dropna(subset=[
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "surface_pressure", "precipitation", "cloud_cover"
    ])
    df["observed_at"] = pd.to_datetime(df["observed_at"])
    df["hour"] = df["observed_at"].dt.hour

    # Encodage cyclique de l'heure
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Duplication pour les 4 activités et calcul du score
    np.random.seed(42)
    morceaux = []
    for act in ACTIVITES:
        temp_df = df.copy()
        temp_df["activity"] = act
        temp_df["score"] = temp_df.apply(lambda r: calculer_score_reference(r, act), axis=1)
        morceaux.append(temp_df)

    full_df = pd.concat(morceaux, ignore_index=True)

    # One-Hot Encoding de la colonne 'activity'
    full_df = pd.get_dummies(full_df, columns=["activity"], prefix="activity")

    # On supprime les colonnes brutes non utilisées par le modèle
    full_df = full_df.drop(columns=["observed_at", "hour"])

    return full_df

def entrainer_et_sauvegarder(dataset):
    """Sépare les données, compare 3 modèles et sauvegarde le meilleur."""

    nom_fichier="meteoscore_model.joblib"
    X = dataset.drop(columns=["score"])
    y = dataset["score"]

    #Séparation 80% entraînement / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    #les 3 modèles à entrainer et comparer
    modeles = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=16, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1),
    }

    meilleur_nom = None
    meilleur_modele = None
    meilleur_r2 = -float("inf")

    print("\n Comparaison des modèles (sur le jeu de test 20%)")
    for nom, modele in modeles.items():
        modele.fit(X_train, y_train)
        preds = modele.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        print(f"{nom:18s} | R² = {r2:.4f} | MAE = {mae:.2f} | RMSE = {rmse:.2f}")

        if r2 > meilleur_r2:
            meilleur_r2 = r2
            meilleur_nom = nom
            meilleur_modele = modele

    # Sauvegarde du meilleur modèle + la liste des colonnes attendues
    artefact = {
        "model": meilleur_modele,
        "model_name": meilleur_nom,
        "features": list(X.columns),
    }
    joblib.dump(artefact, nom_fichier, compress=3)
    print(f"\nMeilleur modèle sauvegardé : {meilleur_nom} (R² = {meilleur_r2:.4f}) -> {nom_fichier}")

if __name__ == "__main__":

    df = recuperer_donnees_meteo()
    print(f"{len(df)} lignes chargées depuis Supabase.")

    dataset = preparer_dataset(df)
    print(f"Dataset prêt : {dataset.shape[0]} lignes, {dataset.shape[1]} colonnes.")

    entrainer_et_sauvegarder(dataset)