from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / 'data/raw/Housing.csv'
INFERENCE_PATH = ROOT / 'data/inference/new_houses.csv'
PROCESSED_PATH = ROOT / 'data/processed/housing_clean.csv'
MODEL_PATH = ROOT / 'models/linear_regression.joblib'
OUTPUT_DIR = ROOT / 'outputs'
TARGET = 'price'
NUMERIC = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
CATEGORICAL = ['mainroad', 'guestroom', 'basement', 'hotwaterheating',
               'airconditioning', 'prefarea', 'furnishingstatus']
FEATURES = NUMERIC + CATEGORICAL
RANDOM_STATE = 42
TEST_SIZE = 0.2
