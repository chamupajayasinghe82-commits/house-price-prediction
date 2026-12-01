
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from src.feature_engineering import build_preprocessor
from src.config.config import RANDOM_STATE


def train_model(X_train, y_train, model_type="linear"):

    if model_type == "linear":
        regressor = LinearRegression()

    elif model_type == "random_forest":
        regressor = RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE
        )

    else:
        raise ValueError(f"Unknown model: {model_type}")

    model = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("regressor", regressor),
    ])

    return model.fit(X_train, y_train)
