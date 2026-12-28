import json

import check_metrics


def write_metrics(tmp_path, r2):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"rmse": 1.0, "mae": 1.0, "r2": r2}))
    return str(path)


def test_passes_when_r2_above_minimum(tmp_path):
    path = write_metrics(tmp_path, 0.90)
    assert check_metrics.main(["--metrics", path, "--min-r2", "0.85"]) == 0


def test_passes_when_r2_exactly_at_minimum(tmp_path):
    path = write_metrics(tmp_path, 0.85)
    assert check_metrics.main(["--metrics", path, "--min-r2", "0.85"]) == 0


def test_fails_when_r2_below_minimum(tmp_path, capsys):
    path = write_metrics(tmp_path, 0.80)
    assert check_metrics.main(["--metrics", path, "--min-r2", "0.85"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_missing_metrics_file_is_an_error(tmp_path):
    missing = str(tmp_path / "nope.json")
    assert check_metrics.main(["--metrics", missing]) == 2


def test_check_metrics_returns_flag_and_value(tmp_path):
    path = write_metrics(tmp_path, 0.9)
    assert check_metrics.check_metrics(path, 0.85) == (True, 0.9)
    assert check_metrics.check_metrics(path, 0.95) == (False, 0.9)
