
import joblib
import pandas as pd
import os

# Project folder
folder = r"C:\Users\ASUS\Desktop\Unsupervised Learning 1"

# File paths
model_path = os.path.join(folder, "kmeans_model.joblib")
preprocessor_path = os.path.join(folder, "preprocessor.joblib")
csv_path = os.path.join(folder, "automobile_clustered.csv")

# Load trained K-Means model
model = joblib.load(model_path)

print("\n========== KMEANS MODEL ==========")
print("Model type:", type(model))
print("Number of training features:", model.n_features_in_)
print("Number of clusters:", model.n_clusters)

if hasattr(model, "feature_names_in_"):
    print("Training columns:", list(model.feature_names_in_))
else:
    print("Training column names are not stored in the model.")

# Load preprocessor
if os.path.exists(preprocessor_path):
    preprocessor = joblib.load(preprocessor_path)

    print("\n========== PREPROCESSOR ==========")
    print("Preprocessor type:", type(preprocessor))

    if hasattr(preprocessor, "feature_names_in_"):
        print("Preprocessor input columns:",
              list(preprocessor.feature_names_in_))

    if hasattr(preprocessor, "get_feature_names_out"):
        try:
            print("Processed columns:",
                  list(preprocessor.get_feature_names_out()))
        except Exception as error:
            print("Could not get processed columns:", error)
else:
    print("\nPreprocessor file not found.")

# Inspect CSV
if os.path.exists(csv_path):
    data = pd.read_csv(csv_path)

    print("\n========== AUTOMOBILE DATASET ==========")
    print("Dataset shape:", data.shape)
    print("Dataset columns:", list(data.columns))
    print(data.head())
else:
    print("\nCSV file not found.")
