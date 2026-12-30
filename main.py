
from fastapi import FastAPI
import joblib
import pandas as pd
import os

app = FastAPI(title="Automobile Clustering API")

# Load saved pipeline
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_FILE = os.path.join(BASE_DIR, "automobile_pipeline.joblib")

pipeline_data = joblib.load(PIPELINE_FILE)

model = pipeline_data["model"]
preprocessor = pipeline_data["preprocessor"]
input_columns = pipeline_data["input_columns"]


@app.get("/")
def home():
    return {
        "message": "Automobile Clustering API is running!"
    }


@app.get("/model-info")
def model_info():
    return {
        "input_columns": input_columns,
        "number_of_input_columns": len(input_columns),
        "number_of_clusters": int(model.n_clusters)
    }


@app.post("/predict")
def predict(data: dict):
    try:
        input_data = pd.DataFrame([data])

        input_data = input_data[input_columns]

        processed_data = preprocessor.transform(input_data)

        prediction = model.predict(processed_data)

        return {
            "predicted_cluster": int(prediction[0])
        }

    except Exception as e:
        return {
            "error": str(e)
        }
