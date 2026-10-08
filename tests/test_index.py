import json
import os

import pandas as pd
import pytest

from features.build import HIST_COLUMNS, PAIR_COLUMNS
from gitrisk.index import index_repo
from gitutil import commit_file, head, init_repo, make_merge_repo, run
from miner.replay import ReplayError, git_dir


def read_index(out):
    with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return meta, pd.read_parquet(os.path.join(out, "features.parquet"))


def test_git_dir(tmp_path):
    r, _ = make_merge_repo(tmp_path / "demo")
    run(tmp_path, "clone", "--bare", str(r), "demo.git")
    assert os.path.samefile(git_dir(r), r / ".git")
    assert os.path.samefile(git_dir(tmp_path / "demo.git"), tmp_path / "demo.git")
    (tmp_path / "plain").mkdir()
    with pytest.raises(ReplayError):
        git_dir(tmp_path / "plain")


def test_index_working_tree_and_bare(tmp_path):
    r, _ = make_merge_repo(tmp_path / "demo")
    out, meta, status = index_repo(r, limit=10, workers=2)
    assert status == "full"
    assert os.path.samefile(out, r / ".git" / "gitrisk")
    for f in ("merges.parquet", "features.parquet", "meta.json"):
        assert (r / ".git" / "gitrisk" / f).exists()
    saved, features = read_index(out)
    assert saved == meta
    assert (saved["rows"], saved["conflicts"], saved["skipped_pr"]) == (2, 1, 2)
    assert saved["head"] == saved["index_sha"] == head(r) and saved["name"] == "demo"
    assert saved["index_rev"] == "main"
    assert set(HIST_COLUMNS) <= set(features.columns)

    run(tmp_path, "clone", "--bare", str(r), "demo.git")
    out_bare, meta_bare, _ = index_repo(tmp_path / "demo.git", limit=10, workers=2, root=str(tmp_path / "ix"))
    assert os.path.samefile(out_bare, tmp_path / "ix")
    assert (meta_bare["rows"], meta_bare["conflicts"], meta_bare["name"]) == (2, 1, "demo")


def test_index_progress(tmp_path):
    r, _ = make_merge_repo(tmp_path / "demo")
    calls = []
    index_repo(r, limit=10, workers=2, progress=lambda *a: calls.append(a))
    for stage in ("replay", "features"):
        seen = [c for c in calls if c[0] == stage]
        assert seen and seen[-1][1] == seen[-1][2] == 2


def test_empty_index(tmp_path):
    r = init_repo(tmp_path / "squash")
    commit_file(r, "a.txt", "1\n", "one")
    commit_file(r, "a.txt", "2\n", "two")
    out, meta, _ = index_repo(r, workers=2)
    saved, features = read_index(out)
    assert (saved["rows"], saved["conflicts"]) == (0, 0)
    assert features.empty
    assert set(PAIR_COLUMNS + HIST_COLUMNS) <= set(features.columns)
