from src.utils.metrics import regression_metrics


def evaluate_model(model, X_test, y_test):
    return regression_metrics(y_test, model.predict(X_test))
