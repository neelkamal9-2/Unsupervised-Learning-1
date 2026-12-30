# Automobile Clustering (Unsupervised Learning)

This project applies unsupervised machine learning (K-Means clustering and PCA) to group automobiles with similar specifications into distinct clusters without relying on target labels.

## Project Structure

```text
Unsupervised Learning 1/
├── automobile_dataset (1).csv    # Raw input dataset
├── automobile_clustering.ipynb   # EDA, preprocessing, K-Means training, and PCA visualization
├── preprocessor.joblib           # Saved scaling and encoding pipeline
├── kmeans_model.joblib           # Saved K-Means clustering model
├── prediction.py                 # Script to predict clusters for new data
├── automobile_clustered.csv      # Clustered output dataset
└── README.md                     # Project documentation