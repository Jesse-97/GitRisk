import argparse
import logging
import math
import posixpath
import re
import time
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

from miner.replay import git, git_dir, merge_base

log = logging.getLogger(__name__)

SIDE_COLUMNS = ["files_changed", "lines_added", "lines_deleted", "commits", "authors"]
PAIR_COLUMNS = (["days_since_divergence"] + [f"{c}_{i}" for i in (1, 2) for c in SIDE_COLUMNS]
                + ["overlap_files", "n_overlap_files", "n_overlap_dirs", "min_hunk_distance", "n_overlapping_hunks"])
HIST_COLUMNS = ["hist_max_past_conflicts", "hist_sum_past_conflicts", "hist_max_conflict_rate"]

HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@")
SHA = re.compile(r"[0-9a-f]{40}")


class GitError(Exception):
    pass


def run(repo, *args):
    res = git(repo, *args)
    if res.returncode != 0:
        raise GitError(f"git {args[0]} exit {res.returncode}: {res.stderr.strip()}")
    return res.stdout


def resolve(repo, *revs):
    if all(SHA.fullmatch(r) for r in revs):
        return revs
    return tuple(run(repo, "rev-parse", *(f"{r}^{{commit}}" for r in revs)).split())


def parse_diff(text):
    files, added, deleted, cur = {}, 0, 0, None
    for line in text.splitlines():
        if line.startswith("diff --git "):
            rest = line[11:]
            if rest.startswith('"'):
                log.warning("skip quoted path: %s", line)
                cur = None
                continue
            cur = rest[2:2 + (len(rest) - 5) // 2]
            files[cur] = []
        elif line.startswith("@@ ") and cur is not None:
            m = HUNK.match(line)
            s = int(m[1])
            c = 1 if m[2] is None else int(m[2])
            deleted += c
            added += 1 if m[3] is None else int(m[3])
            files[cur].append((s, s + c) if c else (s + 1, s + 1))
    return files, added, deleted


def hunk_stats(h1, h2):
    h2 = sorted(h2)
    starts, ends = [s for s, _ in h2], [e for _, e in h2]
    best, touching = math.inf, 0
    for s1, e1 in h1:
        lo, hi = bisect_left(ends, s1), bisect_right(starts, e1)
        if hi > lo:
            touching += hi - lo
            best = 0
        if lo > 0:
            best = min(best, s1 - ends[lo - 1])
        if hi < len(starts):
            best = min(best, starts[hi] - e1)
    return best, touching


def dirs(paths):
    return {posixpath.dirname(p) or "." for p in paths}


def compute_pair_features(repo, p1, p2, history=None, base=None):
    p1, p2 = resolve(repo, p1, p2)
    base = base or merge_base(repo, p1, p2)
    if base is None:
        raise ValueError(f"no merge base for {p1} {p2}")
    out = run(repo, "log", "--no-walk=unsorted", "--format=%H %cI", base, p1, p2)
    dates = {h: datetime.fromisoformat(d) for h, d in (l.split(" ", 1) for l in out.splitlines())}
    f = {"days_since_divergence": (max(dates[p1], dates[p2]) - dates[base]).total_seconds() / 86400}
    sides = []
    for i, p in ((1, p1), (2, p2)):
        emails = run(repo, "log", "--format=%ae", f"{base}..{p}").splitlines()
        files, added, deleted = parse_diff(
            run(repo, "diff", "-U0", "--no-renames", "--no-color", "--no-ext-diff", base, p))
        sides.append(files)
        f |= {f"files_changed_{i}": len(files), f"lines_added_{i}": added, f"lines_deleted_{i}": deleted,
              f"commits_{i}": len(emails), f"authors_{i}": len({e.lower() for e in emails})}
    overlap = sorted(sides[0].keys() & sides[1].keys())
    best, touching = math.inf, 0
    for path in overlap:
        b, t = hunk_stats(sides[0][path], sides[1][path])
        best, touching = min(best, b), touching + t
    f |= {"overlap_files": overlap, "n_overlap_files": len(overlap),
          "n_overlap_dirs": len(dirs(sides[0]) & dirs(sides[1])),
          "min_hunk_distance": float("nan") if best == math.inf else float(best),
          "n_overlapping_hunks": touching}
    if history is not None:
        f |= history_features(overlap, history)
    return f


def history_features(overlap_files, history):
    stats = [history.get(p, (0, 0)) for p in overlap_files]
    conf = [c for c, _ in stats]
    return {"hist_max_past_conflicts": max(conf, default=0),
            "hist_sum_past_conflicts": sum(conf),
            "hist_max_conflict_rate": max((c / o if o else 0.0 for c, o in stats), default=0.0)}


def update_history(history, overlap_files, conflicted_files):
    for p in overlap_files:
        history.setdefault(p, [0, 0])[1] += 1
    for p in conflicted_files:
        history.setdefault(p, [0, 0])[0] += 1


def add_history_features(df):
    df = df.sort_values("commit_date", kind="stable", ignore_index=True)
    history, feats = {}, {}
    for _, g in df.groupby("commit_date", sort=True):
        for i, r in g.iterrows():
            feats[i] = history_features(r.overlap_files, history)
        for _, r in g.iterrows():
            update_history(history, r.overlap_files, r.conflicted_files)
    return df.join(pd.DataFrame.from_dict(feats, orient="index", columns=HIST_COLUMNS))


def build(merges, repo, workers=8, every=200, progress=None, quiet=False):
    rows, failed, start = {}, 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(compute_pair_features, repo, r.parent1, r.parent2, None,
                          r.merge_base if isinstance(r.merge_base, str) else None): i
                for i, r in merges.iterrows()}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                rows[futs[fut]] = fut.result()
            except (GitError, ValueError) as e:
                log.warning("skip %s: %s", merges.at[futs[fut], "merge_sha"], e)
                failed += 1
            if progress:
                progress(n, len(futs))
            if not quiet and (n % every == 0 or n == len(futs)):
                print(f"{n}/{len(futs)} merges, {failed} failed, {time.time() - start:.0f}s", flush=True)
    feats = pd.DataFrame.from_dict(rows, orient="index", columns=PAIR_COLUMNS)
    return add_history_features(merges.join(feats, how="inner"))


def main(argv=None):
    p = argparse.ArgumentParser(description="Compute per-merge features.")
    p.add_argument("merges")
    p.add_argument("--repo", required=True)
    p.add_argument("--out", default="data/features.parquet")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    df = build(pd.read_parquet(a.merges), git_dir(a.repo), a.workers)
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df)} rows to {a.out}")


if __name__ == "__main__":
    main()
