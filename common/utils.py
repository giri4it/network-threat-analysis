# common/utils.py
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Point this to your actual UNSW-NB15 CSV
DATA_PATH = os.environ.get("UNSW_PATH", "data/unsw_normalized.csv")


def load_unsw_dataset(sample_size=5000, test_size=0.2, random_state=42):
    """
    Load and preprocess UNSW-NB15 dataset (or compatible CSV).
    Expects a 'label' column: 1 = malicious, 0 = benign.
    Returns:
        X_train, X_test, y_train, y_test (np.float32, np.int64)
    """
    print(f"[utils] Loading data from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in UNSW CSV")

    y = df["label"].astype(int).values
    X = df.drop(columns=["label"])

    # Optional: keep only numeric
    X = X.select_dtypes(include=[np.number])

    if sample_size and sample_size < len(X):
        X = X.iloc[:sample_size]
        y = y[:sample_size]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype("float32")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"[utils] Dataset loaded. X shape: {X_scaled.shape}, y shape: {y.shape}")
    return X_train, X_test, y_train, y_test


def load_unsw_for_env(sample_size=5000):
    """
    Convenience for RL env: returns X, y as np arrays (no train/test split).
    """
    print(f"[utils] Loading data from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in UNSW CSV")

    y = df["label"].astype(int).values
    X = df.drop(columns=["label"])

    # Optional: keep only numeric
    X = X.select_dtypes(include=[np.number])

    if sample_size and sample_size < len(X):
        X = X.iloc[:sample_size]
        y = y[:sample_size]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype("float32")

    print(f"[utils] Dataset loaded. X shape: {X_scaled.shape}, y shape: {y.shape}")
    return X_scaled, y