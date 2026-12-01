import pandas as pd
from src.config.config import FEATURES, TARGET


def load_data(path):
    """Load the supplied dataset and remove duplicate or incomplete records."""
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    return df[required].drop_duplicates().dropna().reset_index(drop=True)
