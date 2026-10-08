from pathlib import Path

import pandas as pd
import pytest

from dashboard.logic import build_history, file_table, last_changed_by, recommendations
from gitutil import commit_file, head, init_repo, run

ROOT = Path(__file__).resolve().parents[1]


def merges():
    t = pd.to_datetime(["2025-01-03", "2025-01-01", "2025-01-02"], utc=True)
    return pd.DataFrame({"commit_date": t,
                         "overlap_files": [["a", "b"], ["a"], ["a"]],
                         "conflicted_files": [[], ["a"], []]})


def test_build_history():
    history, n = build_history(merges())
    assert n == 3
    assert history == {"a": [1, 3], "b": [0, 1]}
    before, n = build_history(merges(), before=pd.Timestamp("2025-01-02", tz="UTC"))
    assert n == 1
    assert before == {"a": [1, 1]}


def test_file_table():
    history, _ = build_history(merges())
    t = file_table(["b", "a", "new"], history)
    assert list(t["file"]) == ["a", "b", "new"]
    assert t.loc[2, ["past_conflicts", "past_overlaps", "rate"]].tolist() == [0, 0, 0.0]


def test_recommendations():
    assert recommendations(True, ["x.c", "y.c"], 0.1) == ["Merge base into head now; conflicts in: x.c, y.c"]
    assert recommendations(False, [], 0.7) == ["High-risk files in flight; sync with base often"]
    assert recommendations(False, [], 0.2) == []


def test_last_changed_by(tmp_path):
    r = init_repo(tmp_path / "r")
    commit_file(r, "a.txt", "1\n", "base")
    commit_file(r, "b.txt", "1\n", "base b")
    mb = head(r)
    run(r, "-c", "user.name=alice", "commit", "--allow-empty", "-m", "noop")
    (r / "a.txt").write_text("2\n")
    run(r, "add", "a.txt")
    run(r, "-c", "user.name=alice", "commit", "-m", "alice edit")
    out = last_changed_by(str(r / ".git"), mb, "HEAD", ["a.txt", "b.txt"])
    assert out == {"a.txt": "alice", "b.txt": "no changes since divergence"}


@pytest.mark.skipif(not (ROOT / "data/features.parquet").exists(), reason="needs mined data")
def test_app_loads():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=120).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Predict", "Held-out merges", "Results", "Hotspots"]
