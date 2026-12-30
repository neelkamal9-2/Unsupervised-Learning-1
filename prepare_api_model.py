
import pandas as pd
import joblib
import os

# ------------------------------------------------
# 1. Define file paths
# ------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(BASE_DIR, "automobile_clustered.csv")
MODEL_FILE = os.path.join(BASE_DIR, "kmeans_model.joblib")
PREPROCESSOR_FILE = os.path.join(BASE_DIR, "preprocessor.joblib")
OUTPUT_FILE = os.path.join(BASE_DIR, "automobile_pipeline.joblib")

# ------------------------------------------------
# 2. Load dataset
# ------------------------------------------------

data = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# ------------------------------------------------
# 3. Load trained KMeans model
# ------------------------------------------------

model = joblib.load(MODEL_FILE)

print("KMeans model loaded successfully!")

# ------------------------------------------------
# 4. Load preprocessor
# ------------------------------------------------

preprocessor = joblib.load(PREPROCESSOR_FILE)

print("Preprocessor loaded successfully!")

# ------------------------------------------------
# 5. Get original input columns
# ------------------------------------------------

input_columns = list(preprocessor.feature_names_in_)

print("Input columns:", input_columns)
print("Total input columns:", len(input_columns))

# ------------------------------------------------
# 6. Prepare input data
# ------------------------------------------------

X = data[input_columns]

# ------------------------------------------------
# 7. Transform data
# ------------------------------------------------

X_processed = preprocessor.transform(X)

print("Data preprocessing completed!")
print("Processed data shape:", X_processed.shape)

# ------------------------------------------------
# 8. Check feature compatibility
# ------------------------------------------------

if X_processed.shape[1] != model.n_features_in_:
    raise ValueError("Feature count does not match KMeans model!")

print("Feature compatibility confirmed!")

# ------------------------------------------------
# 9. Test clustering prediction
# ------------------------------------------------

predictions = model.predict(X_processed)

print("Clustering prediction successful!")
print("Predicted clusters:", set(predictions))

# ------------------------------------------------
# 10. Save complete API pipeline
# ------------------------------------------------

pipeline_data = {
    "model": model,
    "preprocessor": preprocessor,
    "input_columns": input_columns
}

joblib.dump(pipeline_data, OUTPUT_FILE)

print("\n================================")
print("API PIPELINE SAVED SUCCESSFULLY!")
print("File:", OUTPUT_FILE)
print("================================")
