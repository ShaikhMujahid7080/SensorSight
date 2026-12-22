"""Reusable preprocessing for SensorSight models."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
CATEGORICAL_COLUMNS = ["Type"]


def build_preprocessing_pipeline(num_cols=NUMERIC_COLUMNS, cat_cols=CATEGORICAL_COLUMNS):
    """Build an unfitted transformer for numeric and categorical features."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numeric, list(num_cols)), ("categorical", categorical, list(cat_cols))])
