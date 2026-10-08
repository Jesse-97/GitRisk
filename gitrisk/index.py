import argparse
import json
import logging
import os
from datetime import datetime, timezone

from features.build import build
from miner.replay import git, git_dir, mine, repo_name

INDEX_DIR = "gitrisk"


def index_dir(gd, root=None):
    return root or os.path.join(gd, INDEX_DIR)


def save_index(out, merges, features, meta):
    os.makedirs(out, exist_ok=True)
    merges.to_parquet(os.path.join(out, "merges.parquet"), index=False)
    features.to_parquet(os.path.join(out, "features.parquet"), index=False)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out


def index_repo(path, limit=500, workers=8, root=None, progress=None):
    gd = git_dir(path)
    head = git(gd, "rev-parse", "HEAD").stdout.strip()
    stage = (lambda name: lambda d, t: progress(name, d, t)) if progress else (lambda name: None)
    merges = mine(gd, limit, workers=workers, progress=stage("replay"))
    skipped = merges.attrs.get("skipped_pr", 0)
    features = build(merges, gd, workers, progress=stage("features"))
    if features.empty:
        print("WARNING: no qualifying merges; history features will be 0 for every prediction", flush=True)
    meta = dict(name=repo_name(gd), path=os.path.abspath(path), git_dir=gd, head=head,
                indexed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                limit=limit, rows=len(features), conflicts=int(features["conflicted"].sum()),
                skipped_pr=skipped)
    out = save_index(index_dir(gd, root), merges, features, meta)
    return out, meta


def main(argv=None):
    p = argparse.ArgumentParser(prog="gitrisk", description="Merge conflict risk tool.")
    sub = p.add_subparsers(dest="cmd", required=True)
    ix = sub.add_parser("index", help="Replay and featurize a repo's merge history.")
    ix.add_argument("path")
    ix.add_argument("--limit", type=int, default=500)
    ix.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    out, meta = index_repo(a.path, a.limit, a.workers)
    print(f"indexed {meta['name']}: {meta['rows']} merges, {meta['conflicts']} conflicts, "
          f"{meta['skipped_pr']} PR merges skipped -> {out}")
