import json
import re

import numpy as np
import pandas as pd
import pytest
import skops.io as sio

import train

# A tiny model keeps the whole suite fast; the pipeline structure is what we test.
FAST_MODEL = {"n_estimators": 20}


@pytest.fixture(scope="session")
def data():
    X, y = train.load_data()
    return train.split_data(X, y)


@pytest.fixture(scope="session")
def columns(data):
    X_train = data[0]
    return train.split_columns(X_train)


@pytest.fixture(scope="session")
def fitted_pipe(data, columns):
    X_train, _, y_train, _ = data
    cat_cols, num_cols = columns
    pipe = train.build_pipeline(cat_cols, num_cols, model_params=FAST_MODEL)
    pipe.fit(X_train, y_train)
    return pipe


# --------------------------------------------------------------------------
# Data loading and column detection
# --------------------------------------------------------------------------
def test_load_data_removes_ids_and_target():
    X, y = train.load_data()
    assert train.TARGET_COL not in X.columns
    for id_col in train.ID_COLS:
        assert id_col not in X.columns
    assert len(X) == len(y) > 1000
    assert (y > 0).all()


def test_split_is_reproducible():
    X, y = train.load_data()
    first = train.split_data(X, y)
    second = train.split_data(X, y)
    pd.testing.assert_frame_equal(first[1], second[1])
    assert len(first[1]) == pytest.approx(0.3 * len(X), abs=1)


def test_split_columns_partitions_all_columns(data, columns):
    X_train = data[0]
    cat_cols, num_cols = columns
    assert set(cat_cols).isdisjoint(num_cols)
    assert set(cat_cols) | set(num_cols) == set(X_train.columns)
    assert "Neighborhood" in cat_cols
    assert "Gr Liv Area" in num_cols


def test_split_columns_handles_pandas_string_dtype():
    # Regression test: newer pandas stores text as "string", not "object".
    df = pd.DataFrame(
        {
            "text_object": pd.Series(["a", "b"], dtype="object"),
            "text_string": pd.Series(["a", "b"], dtype="string"),
            "number": [1.0, 2.0],
        }
    )
    cat_cols, num_cols = train.split_columns(df)
    assert set(cat_cols) == {"text_object", "text_string"}
    assert num_cols == ["number"]


# --------------------------------------------------------------------------
# Pipeline behaviour
# --------------------------------------------------------------------------
def test_pipeline_predicts_one_finite_positive_price_per_row(fitted_pipe, data):
    _, X_test, _, _ = data
    preds = fitted_pipe.predict(X_test)
    assert preds.shape == (len(X_test),)
    assert np.isfinite(preds).all()
    assert (preds > 0).all()


def test_pipeline_beats_predicting_the_mean(fitted_pipe, data):
    # Sanity check on model quality, independent of the CI quality gate.
    _, X_test, _, y_test = data
    metrics = train.evaluate(y_test, fitted_pipe.predict(X_test))
    assert metrics["r2"] > 0.5


def test_pipeline_handles_unseen_category(fitted_pipe, data):
    _, X_test, _, _ = data
    row = X_test.head(1).copy()
    row["Neighborhood"] = "NotARealNeighborhood"
    pred = fitted_pipe.predict(row)
    assert np.isfinite(pred).all()


def test_pipeline_handles_missing_values(fitted_pipe, data):
    _, X_test, _, _ = data
    rows = X_test.head(5).copy()
    for col in ["Lot Frontage", "Garage Type", "Bsmt Qual", "Gr Liv Area"]:
        rows[col] = np.nan
    preds = fitted_pipe.predict(rows)
    assert np.isfinite(preds).all()


# --------------------------------------------------------------------------
# Metrics and artifacts
# --------------------------------------------------------------------------
def test_evaluate_perfect_prediction():
    y = np.array([100_000.0, 200_000.0, 300_000.0])
    metrics = train.evaluate(y, y)
    assert metrics == {"rmse": 0.0, "mae": 0.0, "r2": 1.0}


def test_evaluate_known_values():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 190.0])  # both off by 10
    metrics = train.evaluate(y_true, y_pred)
    assert metrics["mae"] == pytest.approx(10.0)
    assert metrics["rmse"] == pytest.approx(10.0)


def test_save_metrics_writes_text_and_json(tmp_path):
    metrics = {"rmse": 25940.751, "mae": 15126.654, "r2": 0.8961}
    train.save_metrics(metrics, results_dir=tmp_path)

    text = (tmp_path / "metrics.txt").read_text()
    assert re.search(r"RMSE = 25,940\.75, MAE = 15,126\.65, R2 Score = 0\.896\.", text)

    loaded = json.loads((tmp_path / "metrics.json").read_text())
    assert loaded == metrics


def test_save_model_round_trip(fitted_pipe, data, tmp_path):
    _, X_test, _, _ = data
    path = train.save_model(fitted_pipe, model_dir=tmp_path)
    reloaded = sio.load(path, trusted=sio.get_untrusted_types(file=path))
    np.testing.assert_allclose(
        reloaded.predict(X_test.head(20)), fitted_pipe.predict(X_test.head(20))
    )


def test_save_plot_creates_png(tmp_path):
    y = np.array([100_000.0, 200_000.0, 300_000.0])
    train.save_plot(y, y * 1.05, results_dir=tmp_path)
    assert (tmp_path / "model_results.png").stat().st_size > 0
