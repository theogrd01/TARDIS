import numpy as np
import pandas as pd


def add_date_features(X_df: pd.DataFrame) -> pd.DataFrame:
    X_df = X_df.copy()

    # Tolère les anciens schémas "Date"
    if "date" not in X_df.columns and "Date" in X_df.columns:
        X_df = X_df.rename(columns={"Date": "date"})

    if "date" not in X_df.columns:
        raise KeyError(
            "Colonne 'date' absente des features. "
            "Normalise les colonnes (lowercase) ou renomme 'Date' -> 'date'."
        )

    dt = pd.to_datetime(X_df["date"], errors="coerce")
    X_df["month"] = dt.dt.month
    X_df["dayofweek"] = dt.dt.dayofweek
    X_df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    return X_df.drop(columns=["date"])


def date_feature_names(transformer, input_features):
    out = [c for c in input_features if c != "date"]
    out += ["month", "dayofweek", "is_weekend"]
    return np.array(out, dtype=object)