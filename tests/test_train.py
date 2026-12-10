import json

import joblib
import numpy as np
import pandas as pd
import pytest

from model.train import EARLY, FULL, check_features, load, time_split, train


def synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 20, n).astype(float) for c in FULL})
    df["n_overlapping_hunks"] = rng.integers(0, 3, n)
    df.loc[rng.random(n) < 0.3, "min_hunk_distance"] = np.nan
    df["conflicted"] = (df["n_overlapping_hunks"] > 1) | (rng.random(n) < 0.05)
    df["commit_date"] = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    return df


def test_time_split_keeps_ties_together():
    df = synthetic(10)
    df["commit_date"] = pd.to_datetime(["2025-01-01"] * 6 + ["2025-01-02"] * 3 + ["2025-01-03"], utc=True)
    df.loc[7, "commit_date"] = df.loc[0, "commit_date"]
    tr, te = time_split(df.sample(frac=1, random_state=1))
    assert tr.commit_date.max() < te.commit_date.min()
    assert len(tr) + len(te) == 10


def test_leak_guard():
    check_features(["hist_max_conflict_rate", "n_overlap_files"])
    with pytest.raises(ValueError):
        check_features(FULL + ["conflicted"])


def test_load_requires_columns(tmp_path):
    path = tmp_path / "f.parquet"
    synthetic().drop(columns=["commits_1"]).to_parquet(path)
    with pytest.raises(KeyError):
        load(path)


def test_train_outputs(tmp_path):
    path = tmp_path / "f.parquet"
    synthetic().to_parquet(path)
    results = train(load(path), tmp_path / "reports", tmp_path / "models")
    assert set(results) == {"rule_files", "rule_hunks", "logreg_full", "lgbm_full", "lgbm_early"}
    rows = [l for l in (tmp_path / "reports" / "metrics.md").read_text().splitlines()
            if l.startswith(("| rule", "| logreg", "| lgbm"))]
    assert len(rows) == 5
    metrics = json.loads((tmp_path / "models" / "metrics.json").read_text())
    assert metrics["test"]["merges"] == 40 and set(metrics["models"]) == set(results)
    assert set(metrics["models"]["lgbm_early"]) == {"PR-AUC", "precision", "recall", "F1"}
    for name, cols in (("lgbm_full", FULL), ("lgbm_early", EARLY)):
        saved = joblib.load(tmp_path / "models" / f"{name}.joblib")
        assert saved["features"] == cols
        assert (tmp_path / "reports" / f"importance_{name}.png").stat().st_size > 0
