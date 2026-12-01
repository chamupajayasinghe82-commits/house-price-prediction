from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config.config import NUMERIC, CATEGORICAL


def build_preprocessor():
    return ColumnTransformer([
        ('numeric', StandardScaler(), NUMERIC),
        ('categorical', OneHotEncoder(handle_unknown='ignore', drop='first'), CATEGORICAL),
    ])
