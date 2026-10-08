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
