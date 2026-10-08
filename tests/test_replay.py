import pytest

from gitutil import commit_file, head, init_repo, run
from miner.replay import mine


@pytest.fixture
def repo(tmp_path):
    r = init_repo(tmp_path / "demo")
    commit_file(r, "a.txt", "base\n", "base")

    run(r, "checkout", "-b", "topic1")
    commit_file(r, "a.txt", "topic\n", "topic1 edit")
    run(r, "checkout", "main")
    commit_file(r, "a.txt", "main\n", "main edit")
    assert run(r, "merge", "--no-ff", "topic1", check=False).returncode != 0
    (r / "a.txt").write_text("resolved\n")
    run(r, "add", "a.txt")
    run(r, "commit", "--no-edit")
    conflict = head(r)

    run(r, "checkout", "-b", "topic2")
    commit_file(r, "b.txt", "b\n", "add b")
    run(r, "checkout", "main")
    run(r, "merge", "--no-ff", "-m", "Merge branch 'topic2'", "topic2")
    clean = head(r)

    run(r, "checkout", "-b", "topic3")
    commit_file(r, "c.txt", "c\n", "add c")
    run(r, "checkout", "main")
    run(r, "merge", "--no-ff", "-m", "Merge pull request #1 from x/topic3", "topic3")
    pr = head(r)

    return r / ".git", conflict, clean, pr


def test_labels(repo):
    git_dir, conflict, clean, pr = repo
    df = mine(str(git_dir), limit=10).set_index("merge_sha")

    assert set(df.index) == {conflict, clean}
    assert pr not in df.index
    assert df.loc[conflict, "conflicted"]
    assert list(df.loc[conflict, "conflicted_files"]) == ["a.txt"]
    assert not df.loc[clean, "conflicted"]
    assert list(df.loc[clean, "conflicted_files"]) == []
    assert df["merge_base"].notna().all()
    assert (df["repo"] == "demo").all()
    assert str(df["commit_date"].dt.tz) == "UTC"
    assert df.loc[clean, "subject"] == "Merge branch 'topic2'"


def test_limit(repo):
    git_dir, _, clean, _ = repo
    df = mine(str(git_dir), limit=1)
    assert list(df["merge_sha"]) == [clean]
