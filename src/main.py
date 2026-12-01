from sklearn.model_selection import train_test_split
from src.config.config import (DATA_PATH, INFERENCE_PATH, PROCESSED_PATH, MODEL_PATH,
                               OUTPUT_DIR, FEATURES, TARGET, RANDOM_STATE, TEST_SIZE)
from src.data_preprocessing import load_data
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.predict import predict_houses
from src.utils.io_utils import save_model, save_metrics
from src.utils.logger import get_logger


def main():
    log = get_logger()
    df = load_data(DATA_PATH)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    log.info('Loaded %s housing records', len(df))
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=TEST_SIZE, random_state=RANDOM_STATE)
    model = train_model(X_train, y_train)
    save_model(model, MODEL_PATH)
    metrics = evaluate_model(model, X_test, y_test)
    save_metrics(metrics, OUTPUT_DIR / 'metrics.json')
    for name, value in metrics.items():
        print(f'{name}: {value:,.4f}')
    predictions = predict_houses(model, INFERENCE_PATH)
    predictions.to_csv(OUTPUT_DIR / 'predictions.csv', index=False)
    log.info('Pipeline completed successfully')
    return metrics
