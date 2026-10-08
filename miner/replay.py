import argparse
import logging
import os
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

log = logging.getLogger(__name__)

PR_PREFIX = "Merge pull request"
PR_SUFFIX = re.compile(r"\(#\d+\)$")
COLUMNS = ["repo", "merge_sha", "author_date", "commit_date", "subject", "parent1", "parent2",
           "merge_base", "conflicted", "conflicted_files"]


class ReplayError(Exception):
    def __init__(self, code, stderr):
        super().__init__(f"exit {code}: {stderr.strip()}")
        self.code = code


def git(repo, *args):
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", "--git-dir", repo, *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


def git_dir(path):
    res = subprocess.run(["git", "-C", str(path), "rev-parse", "--git-dir"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise ReplayError(res.returncode, res.stderr)
    return os.path.abspath(os.path.join(path, res.stdout.strip()))


def repo_name(path):
    path = os.path.normpath(os.path.abspath(path))
    if os.path.basename(path) == ".git":
        path = os.path.dirname(path)
    return os.path.basename(path).removesuffix(".git")


def is_pr_merge(subject):
    return subject.startswith(PR_PREFIX) or bool(PR_SUFFIX.search(subject))


def list_merges(repo, rev="HEAD", limit=3000):
    res = git(repo, "log", rev, "--min-parents=2", "--max-parents=2", "--date-order",
              "--format=%H%x00%P%x00%aI%x00%cI%x00%s")
    if res.returncode != 0:
        raise ReplayError(res.returncode, res.stderr)
    merges, skipped = [], 0
    for line in res.stdout.splitlines():
        sha, parents, author_date, commit_date, subject = line.split("\0", 4)
        if is_pr_merge(subject):
            skipped += 1
            continue
        p1, p2 = parents.split()
        merges.append(dict(merge_sha=sha, parent1=p1, parent2=p2, author_date=author_date,
                           commit_date=commit_date, subject=subject))
        if len(merges) >= limit:
            break
    return merges, skipped


def merge_base(repo, p1, p2):
    res = git(repo, "merge-base", p1, p2)
    return res.stdout.split()[0] if res.returncode == 0 and res.stdout.strip() else None


def replay(repo, p1, p2):
    res = git(repo, "merge-tree", "--write-tree", "--name-only", "--no-messages", "-z", p1, p2)
    if res.returncode == 0:
        return False, []
    if res.returncode == 1:
        return True, sorted({f for f in res.stdout.split("\0")[1:] if f})
    raise ReplayError(res.returncode, res.stderr)


def _replay_one(repo, m):
    conflicted, files = replay(repo, m["parent1"], m["parent2"])
    return dict(merge_base=merge_base(repo, m["parent1"], m["parent2"]),
                conflicted=conflicted, conflicted_files=files)


def mine(repo, limit=3000, rev="HEAD", every=200, workers=8, progress=None, exclude=(), quiet=False):
    say = (lambda *a, **k: None) if quiet else print
    name = repo_name(repo)
    merges, skipped = list_merges(repo, rev, limit)
    merges = [m for m in merges if m["merge_sha"] not in exclude]
    say(f"{len(merges)} merges to replay, {skipped} PR merges skipped", flush=True)
    results, errors, conflicts = {}, Counter(), 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_replay_one, repo, m): i for i, m in enumerate(merges)}
        for n, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            try:
                results[i] = fut.result()
                conflicts += results[i]["conflicted"]
            except ReplayError as e:
                log.warning("skip %s: %s", merges[i]["merge_sha"], e)
                errors[e.code] += 1
            if progress:
                progress(n, len(merges))
            if n % every == 0 or n == len(merges):
                say(f"{n}/{len(merges)} merges, {conflicts} conflicts, "
                    f"{sum(errors.values())} errors, {time.time() - start:.0f}s", flush=True)
    say("errors by exit code:", dict(errors) if errors else "none", flush=True)
    rows = [dict(repo=name, **m, **results[i]) for i, m in enumerate(merges) if i in results]
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("author_date", "commit_date"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df["conflicted"] = df["conflicted"].astype(bool)
    df = df.sort_values("commit_date", ignore_index=True)
    df.attrs["skipped_pr"] = skipped
    df.attrs["errors"] = dict(errors)
    return df


def main(argv=None):
    p = argparse.ArgumentParser(description="Replay merges with git merge-tree to label conflicts.")
    p.add_argument("repo")
    p.add_argument("--limit", type=int, default=3000)
    p.add_argument("--out", default="data/merges.parquet")
    p.add_argument("--rev", default="HEAD")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    df = mine(git_dir(a.repo), a.limit, a.rev)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df)} rows to {a.out}")


if __name__ == "__main__":
    main()
