"""from pydantic import BaseModel
from flask import Flask, request, jsonify
import pandas as pd
import joblib

# Charger le pipeline complet (préprocesseur + modèle)
model = joblib.load("mon_pipeline_model.pkl")


# --- Schéma Pydantic pour valider les données reçues ---
class CreditInput(BaseModel):
    LIMIT_BAL: float
    PAY_AMT1: float
    PAY_AMT2: float
    BILL_AMT2: float
    BILL_AMT3: float
    PAY_0: int
    PAY_2: int
    PAY_3: int
    MARRIAGE: int
    EDUCATION: int

# Création de l'application Flask
app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "API de prédiction du défaut de paiement (Logistic Regression)"})

@app.route("/predire", methods=["POST"])
def predire():
    if not request.json:
        return jsonify({"erreur": "Aucun JSON fourni"}), 400

    try:
        # Validation des données via Pydantic
        data = CreditInput(**request.json)

        # Conversion en DataFrame
        df = pd.DataFrame([data.dict()])

        # Prédiction
        pred = model.predict(df)[0]
        proba = model.predict_proba(df)[0][1]

        return jsonify({
            "donnees": data.dict(),
            "prediction": int(pred),  # 1 = défaut, 0 = pas de défaut
            "probabilite_defaut": float(proba)
        })

    except Exception as e:
        return jsonify({"erreur": str(e)}), 400


# Lancement de l'application
if __name__ == "__main__":
    #app.run(debug=True, port=8000)
    app.run(debug=True, host="0.0.0.0", port=8000)"""
from flask import Flask, request, jsonify
from pydantic import BaseModel, ValidationError
import pandas as pd
import joblib

# Charger le pipeline modèle
model = joblib.load("mon_pipeline_model.pkl")

# Définir les champs attendus pour la prédiction
class CreditInput(BaseModel):
    LIMIT_BAL: float
    PAY_AMT1: float
    PAY_AMT2: float
    BILL_AMT2: float
    BILL_AMT3: float
    PAY_0: int
    PAY_2: int
    PAY_3: int
    MARRIAGE: int
    EDUCATION: int

# Créer l'application Flask
app = Flask(__name__)

# Endpoint racine
@app.route("/", methods=["GET"])
def accueil():
    return jsonify({"message": "API de prédiction du défaut de paiement (Logistic Regression)"})

# Endpoint prédiction
@app.route("/predire", methods=["POST"])
def predire():
    if not request.json:
        return jsonify({"erreur": "Aucun JSON fourni"}), 400

    try:
        # Validation des données avec Pydantic
        data = CreditInput(**request.json)
        df = pd.DataFrame([data.dict()])

        # 🔹 Colonnes numériques en float
        numeric_features = ['LIMIT_BAL','PAY_AMT1','PAY_AMT2','BILL_AMT2','BILL_AMT3']
        df[numeric_features] = df[numeric_features].astype(float)

        # 🔹 Colonnes catégorielles en str (pour correspondre au pipeline)
        categorical_features = ['PAY_0','PAY_2','PAY_3','MARRIAGE','EDUCATION']
        df[categorical_features] = df[categorical_features].astype(str)

        # 🔹 Vérification des types (optionnel, utile pour debug)
        print("Types avant prédiction :")
        print(df.dtypes)

        # Prédiction
        pred = model.predict(df)[0]
        proba = model.predict_proba(df)[0][1]

        return jsonify({
            "donnees": data.dict(),
            "prediction": int(pred),
            "probabilite_defaut": float(proba)
        })

    except ValidationError as ve:
        # Erreur de validation Pydantic
        return jsonify({"erreur": ve.errors()}), 400
    except Exception as e:
        # Toutes les autres erreurs
        return jsonify({"erreur": str(e)}), 400

# Lancer le serveur
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8000)

"""pour faire les tests

curl -X POST http://127.0.0.1:8000/predire \
-H "Content-Type: application/json" \
-d '{
    "LIMIT_BAL": 20000,
    "PAY_AMT1": 1000,
    "PAY_AMT2": 500,
    "BILL_AMT2": 1500,
    "BILL_AMT3": 1200,
    "PAY_0": 1,
    "PAY_2": 0,
    "PAY_3": 0,
    "MARRIAGE": 1,
    "EDUCATION": 2
}'
"""


