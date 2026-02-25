import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(path: str, test_size: float = 0.2, seed: int = 42):
    df = pd.read_csv(path)

    required = {"distance","angle","type","rebound","goal"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in CSV: {sorted(missing)}. Required: {sorted(required)}")

    # One-hot encode shot type
    df = pd.get_dummies(df, columns=["type"], drop_first=False)

    X = df.drop("goal", axis=1)
    y = df["goal"].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if y.nunique() > 1 else None
    )

    feature_names = list(X.columns)
    return X_train, X_test, y_train, y_test, feature_names
