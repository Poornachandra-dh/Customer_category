from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np
import os
import pandas as pd

from src.ingestion import DataIngestion
from src.preprocessing import DataPreprocessing
from src.training import ModelTraining
from src.evaluation import ModelEvaluation
from src.prediction import Prediction

app = Flask(__name__)

MODEL_PATH = "notebook/artifacts/best_model.pkl"


# ---------- HOME ----------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", prediction=None)


# ---------- TRAIN ENDPOINT ----------
@app.route("/train", methods=["POST"])
def train_model():
    # Step 1: Load data
    data_loader = DataIngestion("notebook/data/clustered_data.csv")
    df = data_loader.load_data()

    # Step 2: Preprocess
    preprocessor = DataPreprocessing()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df, target_col="cluster")

    # Step 3: Train
    trainer = ModelTraining()
    model = trainer.train(X_train, y_train)

    # Step 4: Save model
    os.makedirs("notebook/artifacts", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    # Step 5: Evaluate
    evaluator = ModelEvaluation()
    evaluator.evaluate(model, X_test, y_test)

    return jsonify({"message": "Model trained and saved!"})


# ---------- PREDICT ENDPOINT ----------
@app.route("/predict", methods=["POST"])
def predict():
    # Collect form data (from HTML form submission)
    form_data = request.form.to_dict()

    # Convert form values to feature vector (ensure correct order)
    features = [
        float(form_data["Age"]),
        float(form_data["Education"]),
        float(form_data["Marital Status"]),
        float(form_data["Parental Status"]),
        float(form_data["Children"]),
        float(form_data["Income"]),
        float(form_data["Total_Spending"]),
        float(form_data["Days_as_Customer"]),
        float(form_data["Recency"]),
        float(form_data["Wines"]),
        float(form_data["Fruits"]),
        float(form_data["Meat"]),
        float(form_data["Fish"]),
        float(form_data["Sweets"]),
        float(form_data["Gold"]),
        float(form_data["Web"]),
        float(form_data["Catalog"]),
        float(form_data["Store"]),
        float(form_data["Discount Purchases"]),
        float(form_data["Total Promo"]),
        float(form_data["NumWebVisitsMonth"])
    ]

    # Load model
    if not os.path.exists(MODEL_PATH):
        return render_template("index.html", prediction=" Train the model first!")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    predictor = Prediction()
    prediction = predictor.predict(model, np.array([features]))

    return render_template("index.html", prediction=int(prediction[0]))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
