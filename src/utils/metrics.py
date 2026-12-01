from math import sqrt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {'MAE': float(mean_absolute_error(actual, predicted)),
            'MSE': float(mse), 'RMSE': sqrt(mse),
            'R2': float(r2_score(actual, predicted))}
