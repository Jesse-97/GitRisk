import json
import os
from datetime import datetime, timezone

import pandas as pd

from features.build import HIST_COLUMNS, add_history_features, build
from miner.replay import git, git_dir, mine, repo_name

INDEX_DIR = "gitrisk"
INDEX_REFS = ["refs/remotes/origin/main", "refs/remotes/origin/master", "refs/heads/main", "refs/heads/master"]


def index_dir(gd, root=None):
    return root or os.path.join(gd, INDEX_DIR)


def short_ref(ref):
    return ref.removeprefix("refs/remotes/").removeprefix("refs/heads/")


def resolve_index_rev(gd):
    res = git(gd, "symbolic-ref", "-q", "refs/remotes/origin/HEAD")
    origin_head = [res.stdout.strip()] if res.returncode == 0 and res.stdout.strip() else []
    for ref in origin_head + INDEX_REFS + ["HEAD"]:
        r = git(gd, "rev-parse", "--verify", "-q", f"{ref}^{{commit}}")
        if r.returncode == 0:
            return short_ref(ref), r.stdout.strip()
    return "HEAD", None


def save_index(out, merges, features, meta):
    os.makedirs(out, exist_ok=True)
    merges.to_parquet(os.path.join(out, "merges.parquet"), index=False)
    features.to_parquet(os.path.join(out, "features.parquet"), index=False)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out


def load_saved(out):
    p = os.path.join(out, "meta.json")
    if not os.path.exists(p):
        return None, None, None
    with open(p, encoding="utf-8") as f:
        meta = json.load(f)
    return (meta, pd.read_parquet(os.path.join(out, "merges.parquet")),
            pd.read_parquet(os.path.join(out, "features.parquet")))


def indexed_sha(meta):
    return meta.get("index_sha", meta.get("head"))


def index_repo(path, limit=500, workers=8, root=None, progress=None, reindex=False, quiet=False):
    gd = git_dir(path)
    out = index_dir(gd, root)
    rev, sha = resolve_index_rev(gd)
    old_meta, old_merges, old_features = (None, None, None) if reindex else load_saved(out)
    if old_meta and indexed_sha(old_meta) == sha and limit <= old_meta["limit"]:
        return out, old_meta, "reused"

    stage = (lambda name: lambda d, t: progress(name, d, t)) if progress else (lambda name: None)
    exclude = set(old_merges["merge_sha"]) if old_meta else set()
    new = mine(gd, limit, rev=sha or "HEAD", workers=workers, progress=stage("replay"),
               exclude=exclude, quiet=quiet)
    new_features = build(new, gd, workers, progress=stage("features"), quiet=quiet)
    if old_meta and len(new):
        merges = pd.concat([old_merges, new], ignore_index=True).sort_values("commit_date", kind="stable",
                                                                              ignore_index=True)
        features = add_history_features(pd.concat(
            [old_features.drop(columns=HIST_COLUMNS), new_features.drop(columns=HIST_COLUMNS)], ignore_index=True))
    elif old_meta:
        merges, features = old_merges, old_features
    else:
        merges, features = new, new_features
    status = "incremental" if old_meta else "full"
    if features.empty and not quiet:
        print("WARNING: no qualifying merges; history features will be 0 for every prediction", flush=True)
    meta = dict(name=repo_name(gd), path=os.path.abspath(path), git_dir=gd, index_rev=rev, index_sha=sha,
                head=git(gd, "rev-parse", "HEAD").stdout.strip(),
                indexed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                limit=max(limit, old_meta["limit"]) if old_meta else limit,
                rows=len(features), conflicts=int(features["conflicted"].sum()),
                new_rows=len(new), skipped_pr=new.attrs.get("skipped_pr", 0))
    save_index(out, merges, features, meta)
    return out, meta, status
