import itertools
import os
import subprocess

_clock = itertools.count(1_700_000_000, 60)


def run(cwd, *args, check=True):
    t = f"{next(_clock)} +0000"
    env = {**os.environ, "GIT_AUTHOR_DATE": t, "GIT_COMMITTER_DATE": t}
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, capture_output=True, text=True, check=check, env=env,
    )


def init_repo(path):
    path.mkdir()
    run(path, "init", "-b", "main")
    return path


def commit_file(repo, name, text, msg):
    (repo / name).write_text(text)
    run(repo, "add", name)
    run(repo, "commit", "-m", msg)


def head(repo):
    return run(repo, "rev-parse", "HEAD").stdout.strip()


def merge_branch(repo, branch, file, text, msg):
    run(repo, "checkout", "-b", branch)
    commit_file(repo, file, text, f"add {file}")
    run(repo, "checkout", "main")
    run(repo, "merge", "--no-ff", "-m", msg, branch)
    return head(repo)


def make_merge_repo(path):
    r = init_repo(path)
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
    clean = merge_branch(r, "topic2", "b.txt", "b\n", "Merge branch 'topic2'")
    pr = merge_branch(r, "topic3", "c.txt", "c\n", "Merge pull request #1 from x/topic3")
    pr_suffix = merge_branch(r, "topic4", "d.txt", "d\n", "Merge branch 'topic4' (#12)")
    return r, dict(conflict=conflict, clean=clean, pr=pr, pr_suffix=pr_suffix)
