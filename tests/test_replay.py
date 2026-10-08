import pytest

from gitutil import make_merge_repo
from miner.replay import is_pr_merge, mine


@pytest.fixture
def repo(tmp_path):
    r, shas = make_merge_repo(tmp_path / "demo")
    return r / ".git", shas


def test_labels(repo):
    git_dir, s = repo
    df = mine(str(git_dir), limit=10).set_index("merge_sha")

    assert set(df.index) == {s["conflict"], s["clean"]}
    assert df.attrs["skipped_pr"] == 2
    assert df.loc[s["conflict"], "conflicted"]
    assert list(df.loc[s["conflict"], "conflicted_files"]) == ["a.txt"]
    assert not df.loc[s["clean"], "conflicted"]
    assert list(df.loc[s["clean"], "conflicted_files"]) == []
    assert df["merge_base"].notna().all()
    assert (df["repo"] == "demo").all()
    assert str(df["commit_date"].dt.tz) == "UTC"
    assert df.loc[s["clean"], "subject"] == "Merge branch 'topic2'"


def test_limit(repo):
    git_dir, s = repo
    df = mine(str(git_dir), limit=1)
    assert list(df["merge_sha"]) == [s["clean"]]


@pytest.mark.parametrize("subject,expected", [
    ("Merge pull request #1 from x/y", True),
    ("Merge branch 'a' (#12)", True),
    ("Merge branch 'a' (#12) more", False),
    ("Merge branch 'a'", False),
    ("Merge branch 'a' (#x)", False),
])
def test_is_pr_merge(subject, expected):
    assert is_pr_merge(subject) == expected
