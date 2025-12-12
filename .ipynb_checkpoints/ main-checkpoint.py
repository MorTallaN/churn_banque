from pydantic import BaseModel
from flask import Flask, request, jsonify
import pandas as pd
import joblib

# Charger le pipeline complet (préprocesseur + modèle)
model = joblib.load("mon_pipeline_model.pkl")

# Variables utilisées par le modèle
numeric_features = [ 
    'LIMIT_BAL', 'PAY_AMT1', 'PAY_AMT2', 'BILL_AMT2', 'BILL_AMT3'
]

categorical_features = [
    'PAY_0','PAY_2', 'PAY_3', 'MARRIAGE', 'EDUCATION'
]

all_features = numeric_features + categorical_features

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
    app.run(debug=True, port=8000)
