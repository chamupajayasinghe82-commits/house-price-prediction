
import pandas as pd
from src.config.config import FEATURES, TARGET, NUMERIC, CATEGORICAL


def load_data(path):
    """Load, clean and validate the housing dataset."""

    df = pd.read_csv(path)

    # Check required columns
    required = FEATURES + [TARGET]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df[required].copy()

    # Convert numerical columns to numeric values
    for column in NUMERIC + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Standardize categorical values
    for column in CATEGORICAL:
        df[column] = df[column].astype("string").str.strip().str.lower()

    # Remove missing and duplicate records
    df = df.dropna().drop_duplicates()

    # Remove invalid property records
    df = df[
        (df["price"] > 0)
        & (df["area"] > 0)
        & (df["bedrooms"] > 0)
        & (df["bathrooms"] > 0)
        & (df["stories"] > 0)
        & (df["parking"] >= 0)
    ]

    return df.reset_index(drop=True)

