from pathlib import Path

import pandas as pd
import pytest

from dashboard.logic import (build_history, check_pair, dedupe, default_base, file_table, last_changed_by,
                             list_branches, radar, recommendations)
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


class Stub:
    def __init__(self, by_files):
        self.by_files = by_files

    def predict_proba(self, X):
        p = X["files_changed_2"].map(self.by_files).to_numpy()
        return pd.DataFrame({0: 1 - p, 1: p}).to_numpy()


def bundle(by_files):
    return {"model": Stub(by_files), "features": ["files_changed_2"]}


def branch(r, name, file, text, start="main"):
    run(r, "checkout", "-q", "-b", name, start)
    commit_file(r, file, text, name)
    run(r, "checkout", "-q", "main")


@pytest.fixture
def radar_repo(tmp_path):
    r = init_repo(tmp_path / "radar")
    commit_file(r, "a.txt", "base\n", "base")
    branch(r, "conflicting", "a.txt", "theirs\n")
    branch(r, "risky", "x.txt", "x\n")
    run(r, "checkout", "-q", "risky")
    commit_file(r, "y.txt", "y\n", "risky 2")
    run(r, "checkout", "-q", "main")
    branch(r, "calm", "c.txt", "c\n")
    run(r, "branch", "merged")
    run(r, "checkout", "-q", "--orphan", "orphan")
    commit_file(r, "o.txt", "o\n", "orphan")
    run(r, "checkout", "-q", "-f", "main")
    commit_file(r, "a.txt", "ours\n", "main edit")
    run(tmp_path, "clone", "-q", str(r), "clone")
    c = tmp_path / "clone"
    run(c, "branch", "-q", "--track", "risky", "origin/risky")
    return c


def test_list_branches_and_default_base(radar_repo):
    refs = list_branches(str(radar_repo / ".git"))
    names = [x["name"] for x in refs]
    assert "origin/HEAD" not in names and "origin" not in names
    assert {"main", "risky", "origin/main", "origin/risky", "origin/orphan"} <= set(names)
    assert default_base(names) == "main"
    assert default_base(["origin/master", "dev"]) == "origin/master"
    deduped = {d["branch"]: d["aliases"] for d in dedupe(refs, "main")}
    assert deduped["risky"] == ["origin/risky"]
    assert "origin/risky" not in deduped
    assert "origin/main" not in deduped
    by_remote = {d["branch"] for d in dedupe(refs, "origin/main")}
    assert "main" not in by_remote and "origin/main" not in by_remote


def test_diverged_base_copy_is_kept(radar_repo):
    run(radar_repo, "checkout", "-q", "main")
    commit_file(radar_repo, "local.txt", "l\n", "local only")
    refs = list_branches(str(radar_repo / ".git"))
    assert "origin/main" in {d["branch"] for d in dedupe(refs, "main")}


def test_radar(radar_repo):
    gd = str(radar_repo / ".git")
    refs = list_branches(gd)
    models = {"early": bundle({1: 0.2, 2: 0.7}), "full": bundle({1: 0.1, 2: 0.9})}
    table, nothing, errors, truncated = radar(gd, "main", refs, {}, models, workers=2)
    assert list(table["branch"]) == ["origin/conflicting", "risky", "origin/calm"]
    assert list(table["status"]) == ["Conflict now", "At risk", "OK"]
    assert table.loc[0, "conflicting files"] == "a.txt"
    assert table.loc[1, "same commit as"] == "origin/risky"
    assert list(table.columns[:3]) == ["branch", "status", "early risk score"]
    assert "origin/main" not in " ".join(table["branch"])
    assert any("origin/merged" in n for n in nothing)
    assert not any("origin/main" in n for n in nothing)
    assert [b for b, _ in errors] == ["origin/orphan"]
    assert truncated == 0


def test_check_pair(radar_repo):
    gd = str(radar_repo / ".git")
    models = {"early": bundle({1: 0.2, 2: 0.7}), "full": bundle({1: 0.1, 2: 0.9})}
    r = check_pair(gd, "main", "origin/conflicting", {"a.txt": [2, 4]}, models)
    assert (r["status"], r["conflicted"], r["files"]) == ("Conflict now", True, ["a.txt"])
    assert r["table"].loc[0, ["file", "past_conflicts", "rate"]].tolist() == ["a.txt", 2, 0.5]
    assert r["table"].loc[0, "last_changed_by"] == "t"
    assert r["recommendations"] == ["Merge base into head now; conflicts in: a.txt"]
    assert check_pair(gd, "main", "risky", {}, models)["status"] == "At risk"


def test_app_loads(radar_repo):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=120)
    at.session_state["repo"] = str(radar_repo)
    at.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Branch radar", "Check a branch", "Hotspots", "About the model"]
    assert at.title[0].value == "clone"
    assert {m.label: m.value for m in at.metric}["Conflict now"] == "1"
    assert list(at.dataframe[0].value["branch"])[0] == "origin/conflicting"
