import pandas as pd
import numpy as np
import joblib
import os

# Folder where your files are saved
BASE_DIR = r"C:\Users\ASUS\Desktop\Unsupervised Learning 1"

def load_artifacts():
    """Load the saved preprocessor and K-Means model."""
    preprocessor_path = os.path.join(BASE_DIR, "preprocessor.joblib")
    model_path = os.path.join(BASE_DIR, "kmeans_model.joblib")

    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    return preprocessor, model

def clean_raw_data(df):
    """Apply the same basic cleaning done before preprocessing."""
    df = df.copy()
    df = df.replace("?", np.nan)

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = pd.to_numeric(df[col], errors="ignore")
    return df

def predict_clusters(input_csv, output_csv="predicted_automobiles.csv"):
    # 1. Load saved preprocessor and model
    preprocessor, model = load_artifacts()

    # 2. Load the data you want to predict on
    df_new = pd.read_csv(input_csv)
    print(f"Loaded {len(df_new)} rows from {input_csv}")

    # 3. Clean placeholder values ('?') and convert numeric strings
    df_clean = clean_raw_data(df_new)

    # 4. Transform using the saved preprocessor (DO NOT use fit_transform!)
    X_new = preprocessor.transform(df_clean)

    # 5. Predict which cluster each row belongs to
    df_new["predicted_cluster"] = model.predict(X_new)

    # 6. Save results to a new CSV
    output_path = os.path.join(BASE_DIR, output_csv)
    df_new.to_csv(output_path, index=False)
    print(f"Saved predictions to: {output_path}")
    print("\nPredicted cluster counts:")
    print(df_new["predicted_cluster"].value_counts())

    return df_new

if __name__ == "__main__":
    # Replace with a new CSV file when you have one.
    # For testing right now, we use your existing dataset:
    sample_input = os.path.join(BASE_DIR, "automobile_dataset (1).csv")
    predict_clusters(sample_input)