import pandas as pd
from src.config.config import FEATURES


def predict_houses(model, path):
    houses = pd.read_csv(path)
    houses['predicted_price'] = model.predict(houses[FEATURES]).round(2)
    return houses
