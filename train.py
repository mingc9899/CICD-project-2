import json
import os

import matplotlib

matplotlib.use("Agg")  # headless backend: works in CI with no display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skops.io as sio
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data", "AmesHousing.csv")
MODEL_DIR = os.path.join(BASE_DIR, "Model")
RESULTS_DIR = os.path.join(BASE_DIR, "Results")

TARGET_COL = "SalePrice"
ID_COLS = ["Order", "PID", "Id"]
RANDOM_STATE = 125
TEST_SIZE = 0.3
MODEL_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "random_state": RANDOM_STATE,
}


def load_data(path=DATA_PATH):
    """Load the housing CSV, shuffle it, and return (features, target)."""
    df = pd.read_csv(path)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL].values
    return X, y


def split_data(X, y):
    """Hold out 30% of the rows for testing (reproducible)."""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def split_columns(X):
    """Return (categorical_columns, numeric_columns) using pandas dtype checks.

    is_numeric_dtype works for both the classic `object` dtype and pandas'
    newer `string` dtype, unlike comparing dtype names directly.
    """
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    return cat_cols, num_cols


def build_pipeline(cat_cols, num_cols, model_params=None):
    """Preprocessing (impute/encode/scale) + LightGBM regressor in one Pipeline."""
    params = {**MODEL_PARAMS, **(model_params or {})}
    transform = ColumnTransformer(
        [
            (
                "cat_imputer_encoder",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            ),
            (
                "num_imputer_scaler",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", transform),
            ("model", LGBMRegressor(**params)),
        ]
    )


def evaluate(y_true, y_pred):
    """Return RMSE, MAE and R2 as a dict of plain floats."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_metrics(metrics, results_dir=RESULTS_DIR):
    """Write metrics.txt (human-readable, used in the report) and metrics.json."""
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "metrics.txt"), "w") as outfile:
        outfile.write(
            f"\nRMSE = {metrics['rmse']:,.2f}, MAE = {metrics['mae']:,.2f}, "
            f"R2 Score = {metrics['r2']:.3f}."
        )
    with open(os.path.join(results_dir, "metrics.json"), "w") as outfile:
        json.dump(metrics, outfile, indent=2)


def save_plot(y_true, y_pred, results_dir=RESULTS_DIR):
    """Predicted-vs-actual scatter plot (the regression analogue of a confusion matrix)."""
    os.makedirs(results_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.4, edgecolor="k")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set_xlabel("Actual SalePrice")
    ax.set_ylabel("Predicted SalePrice")
    ax.set_title("Predicted vs. Actual House Prices")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "model_results.png"), dpi=120)
    plt.close(fig)


def save_model(pipe, model_dir=MODEL_DIR):
    """Serialize the fitted pipeline with skops and return the file path."""
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "house_price_pipeline.skops")
    sio.dump(pipe, model_path)
    return model_path


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cat_cols, num_cols = split_columns(X)

    pipe = build_pipeline(cat_cols, num_cols)
    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_test)

    metrics = evaluate(y_test, predictions)
    print(
        f"RMSE: {metrics['rmse']:,.2f}  MAE: {metrics['mae']:,.2f}  "
        f"R2: {metrics['r2']:.3f}"
    )
    save_metrics(metrics)
    save_plot(y_test, predictions)

    model_path = save_model(pipe)
    trusted_types = sio.get_untrusted_types(file=model_path)
    print("Untrusted types found on save:", trusted_types)
    print(sio.load(model_path, trusted=trusted_types))


if __name__ == "__main__":
    main()
