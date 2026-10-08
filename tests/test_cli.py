import os
from types import SimpleNamespace

import pandas as pd
import pytest

from dashboard.logic import choose_base, list_branches, repo_from_argv
from gitrisk import cli
from gitrisk.index import index_repo
from gitutil import commit_file, init_repo, make_merge_repo, merge_branch, run


def conflict_merge(r, branch, mine, theirs):
    run(r, "checkout", "-q", "-b", branch)
    commit_file(r, "a.txt", theirs, branch)
    run(r, "checkout", "-q", "main")
    commit_file(r, "a.txt", mine, f"main before {branch}")
    run(r, "merge", "--no-ff", branch, check=False)
    commit_file(r, "a.txt", "resolved again\n", f"Merge branch '{branch}'")


@pytest.fixture
def repo(tmp_path):
    return make_merge_repo(tmp_path / "demo")[0]


def one_line_error(capsys):
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("gitrisk: ")
    return err[0]


def test_second_index_reuses(repo):
    _, meta, status = index_repo(repo, limit=10, workers=2)
    assert status == "full"
    _, meta2, status2 = index_repo(repo, limit=10, workers=2)
    assert status2 == "reused" and meta2 == meta


def test_new_merge_is_incremental(repo):
    index_repo(repo, limit=10, workers=2)
    conflict_merge(repo, "topic5", "mine\n", "theirs\n")
    calls = []
    out, meta, status = index_repo(repo, limit=10, workers=2, progress=lambda *a: calls.append(a))
    assert status == "incremental"
    assert (meta["rows"], meta["new_rows"], meta["conflicts"]) == (3, 1, 2)
    assert {c[2] for c in calls if c[0] == "replay"} == {1}
    features = pd.read_parquet(os.path.join(out, "features.parquet")).sort_values("commit_date")
    assert features.iloc[-1]["hist_sum_past_conflicts"] == 1
    assert features.iloc[0]["hist_sum_past_conflicts"] == 0


def test_smaller_limit_reuses_bigger_index(repo):
    _, meta, _ = index_repo(repo, limit=10, workers=2)
    _, meta2, status = index_repo(repo, limit=1, workers=2)
    assert status == "reused" and meta2["rows"] == meta["rows"] == 2 and meta2["limit"] == 10


def test_reindex_rebuilds(repo):
    index_repo(repo, limit=10, workers=2)
    _, meta, status = index_repo(repo, limit=10, workers=2, reindex=True)
    assert status == "full" and meta["rows"] == 2


def test_feature_branch_checkout_reuses(repo):
    _, meta, _ = index_repo(repo, limit=10, workers=2)
    run(repo, "checkout", "-q", "-b", "feature")
    commit_file(repo, "f.txt", "f\n", "feature work")
    _, meta2, status = index_repo(repo, limit=10, workers=2)
    assert status == "reused" and meta2["rows"] == meta["rows"] and meta2["index_rev"] == "main"


def test_index_from_cwd(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    assert cli.main(["index", "--workers", "2"]) == 0
    assert "Indexed 2 merges from main" in capsys.readouterr().out
    assert cli.main(["index"]) == 0
    assert "Using existing index" in capsys.readouterr().out


def test_non_repo_exits_1(tmp_path, capsys):
    (tmp_path / "plain").mkdir()
    with pytest.raises(SystemExit) as e:
        cli.main(["index", str(tmp_path / "plain")])
    assert e.value.code == 1
    assert one_line_error(capsys).startswith("gitrisk: Not inside a git repository")


def test_no_args_from_non_repo_exits_1(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code == 1
    assert "Not inside a git repository" in one_line_error(capsys)


def test_shallow_repo_exits_1(repo, tmp_path, capsys):
    run(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), "shallow")
    with pytest.raises(SystemExit) as e:
        cli.main(["index", str(tmp_path / "shallow")])
    assert e.value.code == 1
    assert "git fetch --unshallow" in one_line_error(capsys)


def test_git_version_parsing(repo, monkeypatch, capsys):
    assert cli.parse_git_version("git version 2.49.0.windows.1") == (2, 49)
    assert cli.parse_git_version("git version 2.37.1") == (2, 37)
    real = cli.git
    monkeypatch.setattr(cli, "git", lambda *a: SimpleNamespace(stdout="git version 2.37.1\n", returncode=0)
                        if a == ("--version",) else real(*a))
    with pytest.raises(SystemExit) as e:
        cli.main(["index", str(repo)])
    assert e.value.code == 1
    assert one_line_error(capsys) == "gitrisk: gitrisk needs git >= 2.38 (found 2.37)"


def test_radar_prints_table(repo, capsys):
    run(repo, "checkout", "-q", "-b", "feature")
    commit_file(repo, "a.txt", "feature\n", "feature edit")
    run(repo, "checkout", "-q", "main")
    commit_file(repo, "a.txt", "main again\n", "main edit")
    merge_branch(repo, "side", "s.txt", "s\n", "Merge branch 'side'")
    run(repo, "branch", "-q", "calm", "main~1")
    run(repo, "checkout", "-q", "calm")
    commit_file(repo, "z.txt", "z\n", "calm work")
    run(repo, "checkout", "-q", "main")
    assert cli.main(["radar", str(repo), "--base", "main", "--workers", "2"]) == 0
    out = capsys.readouterr().out
    header = next(l for l in out.splitlines() if l.strip().startswith("branch"))
    assert header.split()[:3] == ["branch", "status", "early"]
    feature = next(l for l in out.splitlines() if l.strip().startswith("feature"))
    assert "Conflict now" in feature and "a.txt" in feature
    assert "Base: main" in out and "Nothing to merge:" in out


def test_radar_unknown_base(repo, capsys):
    with pytest.raises(SystemExit):
        cli.main(["radar", str(repo), "--base", "nope"])
    assert one_line_error(capsys) == "gitrisk: Unknown base branch: nope"


def test_default_base_follows_origin_when_behind(tmp_path):
    src = init_repo(tmp_path / "src")
    commit_file(src, "a.txt", "1\n", "one")
    run(tmp_path, "clone", "-q", str(src), "clone")
    clone = tmp_path / "clone"
    gd = str(clone / ".git")
    assert choose_base(gd, list_branches(gd)) == ("main", None)
    commit_file(src, "a.txt", "2\n", "two")
    run(clone, "fetch", "-q")
    assert choose_base(gd, list_branches(gd)) == (
        "origin/main", "Local main is 1 commit behind origin; comparing against origin/main. Pull to update.")


def test_run_launches_dashboard(repo, monkeypatch, capsys):
    launched, opened = [], []

    class Proc:
        returncode = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(cli, "spawn", lambda cmd: launched.append(cmd) or Proc())
    monkeypatch.setattr(cli, "wait_healthy", lambda url, proc, timeout=30: True)
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    assert cli.main(["run", str(repo), "--workers", "2"]) == 0
    cmd = launched[0]
    port = cmd[cmd.index("--server.port") + 1]
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith(os.path.join("dashboard", "app.py"))
    assert cmd[cmd.index("--server.headless") + 1] == "true"
    assert cmd[-3:] == ["--", "--repo", os.path.normpath(str(repo))]
    assert opened == [f"http://localhost:{port}"]
    assert f"http://localhost:{port}" in capsys.readouterr().out


def test_repo_from_argv():
    assert repo_from_argv(["--repo", "x"]) == "x"
    assert repo_from_argv(["-q", "tests"]) is None
