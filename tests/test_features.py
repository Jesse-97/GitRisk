import math

import pandas as pd

from features.build import add_history_features, build, compute_pair_features
from gitutil import commit_file, init_repo, run
from miner.replay import mine

BASE = "".join(f"line{i}\n" for i in range(1, 51))
HIST = ["hist_max_past_conflicts", "hist_sum_past_conflicts", "hist_max_conflict_rate"]


def edit(text, n, new):
    lines = text.splitlines(keepends=True)
    lines[n - 1] = new + "\n"
    return "".join(lines)


def pair(tmp_path, main_line, topic_line, topic_file="a.txt"):
    r = init_repo(tmp_path / "r")
    commit_file(r, "a.txt", BASE, "base")
    run(r, "checkout", "-b", "topic")
    text = edit(BASE, topic_line, "topic") if topic_file == "a.txt" else "new\n"
    commit_file(r, topic_file, text, "topic")
    run(r, "checkout", "main")
    if main_line:
        commit_file(r, "a.txt", edit(BASE, main_line, "main"), "main")
    return str(r / ".git")


def test_separate_hunks(tmp_path):
    f = compute_pair_features(pair(tmp_path, 1, 40), "main", "topic")
    assert f["n_overlap_files"] == 1
    assert f["overlap_files"] == ["a.txt"]
    assert f["min_hunk_distance"] == 38
    assert f["n_overlapping_hunks"] == 0
    assert f["commits_1"] == f["commits_2"] == 1


def test_same_line(tmp_path):
    f = compute_pair_features(pair(tmp_path, 1, 1), "main", "topic")
    assert f["min_hunk_distance"] == 0
    assert f["n_overlapping_hunks"] == 1


def test_no_overlap(tmp_path):
    f = compute_pair_features(pair(tmp_path, 1, 0, topic_file="b.txt"), "main", "topic")
    assert f["n_overlap_files"] == 0
    assert math.isnan(f["min_hunk_distance"])


def test_base_equals_p1(tmp_path):
    f = compute_pair_features(pair(tmp_path, None, 5), "main", "topic")
    assert f["files_changed_1"] == 0
    assert f["commits_1"] == 0
    assert f["files_changed_2"] == 1
    assert f["days_since_divergence"] > 0


def test_history_sequence(tmp_path):
    r = init_repo(tmp_path / "r")
    commit_file(r, "a.txt", BASE, "base")
    run(r, "checkout", "-b", "t1")
    commit_file(r, "a.txt", edit(BASE, 1, "t1"), "t1")
    run(r, "checkout", "main")
    commit_file(r, "a.txt", edit(BASE, 1, "main"), "main")
    run(r, "merge", "--no-ff", "t1", check=False)
    resolved = edit(BASE, 1, "resolved")
    commit_file(r, "a.txt", resolved, "merge t1")
    run(r, "checkout", "-b", "t2")
    commit_file(r, "a.txt", edit(resolved, 40, "t2"), "t2")
    run(r, "checkout", "main")
    commit_file(r, "a.txt", edit(resolved, 10, "main2"), "main2")
    run(r, "merge", "--no-ff", "-m", "Merge branch 't2'", "t2")

    git_dir = str(r / ".git")
    df = build(mine(git_dir, limit=10), git_dir, workers=2)
    assert len(df) == 2
    first, second = df.iloc[0], df.iloc[1]
    assert first["conflicted"] and not second["conflicted"]
    assert all(first[c] == 0 for c in HIST)
    assert second["hist_sum_past_conflicts"] == 1
    assert second["hist_max_conflict_rate"] == 1.0


def test_same_commit_date_not_visible():
    t = pd.Timestamp("2026-01-01", tz="UTC")
    df = pd.DataFrame({"commit_date": [t, t], "overlap_files": [["a"], ["a"]],
                       "conflicted_files": [["a"], ["a"]]})
    out = add_history_features(df)
    assert (out[HIST] == 0).all().all()
