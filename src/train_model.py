from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from src.feature_engineering import build_preprocessor


def train_model(X_train, y_train):
    model = Pipeline([
        ('preprocessing', build_preprocessor()),
        ('regressor', LinearRegression()),
    ])
    return model.fit(X_train, y_train)
