import numpy as np
from sklearn.model_selection import train_test_split
from src.config.config import DATA_PATH, INFERENCE_PATH, FEATURES, TARGET
from src.data_preprocessing import load_data
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.predict import predict_houses


def test_pipeline():
    df = load_data(DATA_PATH)
    assert len(df) > 0
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    assert all(np.isfinite(list(metrics.values())))
    assert metrics['MAE'] >= 0
    predictions = predict_houses(model, INFERENCE_PATH)
    assert len(predictions) == 3
    assert np.isfinite(predictions['predicted_price']).all()
