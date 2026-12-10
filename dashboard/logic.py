import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from features.build import GitError, compute_pair_features, resolve, run, update_history
from gitrisk.index import index_dir, load_saved
from miner.replay import ReplayError, git, merge_base, replay

COLS = ["file", "past_conflicts", "past_overlaps", "rate"]
STATUS_ORDER = ["Conflict now", "At risk", "OK"]
RADAR_COLS = ["branch", "status", "early risk score", "ahead", "behind", "conflicting files",
              "full risk score", "same commit as"]
BASE_PREFERENCE = ["main", "master", "origin/main", "origin/master"]


def load_index(gd):
    meta, _, features = load_saved(index_dir(gd))
    return meta, features


def app_args(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--repo")
    p.add_argument("--base")
    return p.parse_known_args(argv)[0]


def list_branches(gd):
    out = run(gd, "for-each-ref", "--sort=-committerdate",
              "--format=%(refname)%00%(refname:short)%00%(objectname)%00%(symref)", "refs/heads", "refs/remotes")
    refs = []
    for line in out.splitlines():
        full, name, sha, symref = line.split("\0")
        if symref or full.endswith("/HEAD"):
            continue
        local = full.startswith("refs/heads/")
        short = name if local else full.removeprefix("refs/remotes/").split("/", 1)[-1]
        refs.append(dict(name=name, sha=sha, local=local, short=short))
    return refs


def default_base(names):
    return next((b for b in BASE_PREFERENCE if b in names), names[0] if names else "")


def choose_base(gd, refs):
    names = {r["name"] for r in refs}
    local = next((b for b in ("main", "master") if b in names), None)
    if local and f"origin/{local}" in names:
        behind = int(run(gd, "rev-list", "--count", f"{local}..origin/{local}").strip() or 0)
        if behind:
            s = "" if behind == 1 else "s"
            return (f"origin/{local}", f"Local {local} is {behind} commit{s} behind origin; "
                                       f"comparing against origin/{local}. Pull to update.")
    return default_base([r["name"] for r in refs]), None


def is_base_copy(r, base_ref):
    return base_ref is not None and r["short"] == base_ref["short"] and r["sha"] == base_ref["sha"]


def dedupe(refs, base):
    base_ref = next((r for r in refs if r["name"] == base), None)
    groups = {}
    for r in refs:
        if r["name"] != base and not is_base_copy(r, base_ref):
            groups.setdefault(r["sha"], []).append(r)
    out = []
    for sha, rs in groups.items():
        primary = next((r for r in rs if r["local"]), rs[0])
        out.append(dict(branch=primary["name"], sha=sha, aliases=[r["name"] for r in rs if r is not primary]))
    return out


def scan_branch(gd, base_sha, cand, history):
    r = dict(branch=cand["branch"], aliases=cand["aliases"])
    try:
        behind, ahead = map(int, run(gd, "rev-list", "--left-right", "--count",
                                     f"{base_sha}...{cand['sha']}").split())
        r.update(ahead=ahead, behind=behind)
        if ahead == 0:
            return r
        r["feats"] = compute_pair_features(gd, base_sha, cand["sha"], history)
        r["conflicted"], r["files"] = replay(gd, base_sha, cand["sha"])
    except (GitError, ReplayError, ValueError) as e:
        r["error"] = str(e)
    return r


def status(conflicted, early):
    return "Conflict now" if conflicted else "At risk" if early >= 0.5 else "OK"


def radar(gd, base, refs, history, bundles, cap=50, workers=8, progress=None):
    base_sha = resolve(gd, base)[0]
    cands = dedupe(refs, base)
    truncated = max(0, len(cands) - cap)
    cands = cands[:cap]
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(scan_branch, gd, base_sha, c, history) for c in cands]
        for n, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if progress:
                progress(n, len(futs))
    errors = [(r["branch"], r["error"]) for r in results if "error" in r]
    nothing = sorted(", ".join([r["branch"], *r["aliases"]]) for r in results
                     if "error" not in r and r["ahead"] == 0)
    scored = [r for r in results if "feats" in r]
    table = pd.DataFrame(columns=RADAR_COLS)
    if scored:
        early = score(bundles["early"], [r["feats"] for r in scored])
        full = score(bundles["full"], [r["feats"] for r in scored])
        table = pd.DataFrame([{
            "branch": r["branch"], "status": status(r["conflicted"], e), "early risk score": e,
            "ahead": r["ahead"], "behind": r["behind"], "conflicting files": ", ".join(r["files"]),
            "full risk score": f, "same commit as": ", ".join(r["aliases"]),
        } for r, e, f in zip(scored, early, full)], columns=RADAR_COLS)
        table["status"] = pd.Categorical(table["status"], STATUS_ORDER, ordered=True)
        table = table.sort_values(["status", "early risk score"], ascending=[True, False], ignore_index=True)
        table["status"] = table["status"].astype(str)
    return table, nothing, errors, truncated


def build_history(merges, before=None):
    df = merges.sort_values("commit_date", kind="stable")
    if before is not None:
        df = df[df["commit_date"] < before]
    history = {}
    for r in df.itertuples():
        update_history(history, r.overlap_files, r.conflicted_files)
    return history, len(df)


def _rows(files, history):
    rows = []
    for f in files:
        c, o = history.get(f, (0, 0))
        rows.append((f, c, o, c / o if o else 0.0))
    return pd.DataFrame(rows, columns=COLS)


def file_table(files, history):
    return _rows(files, history).sort_values(["rate", "past_conflicts"], ascending=False, ignore_index=True)


def hotspots(history, n=20):
    return _rows(history, history).sort_values(["past_conflicts", "rate"], ascending=False,
                                               ignore_index=True).head(n)


def score(bundle, rows):
    X = pd.DataFrame([rows] if isinstance(rows, dict) else rows)[bundle["features"]]
    return bundle["model"].predict_proba(X)[:, 1]


def recommendations(conflicted, conflict_files, early_score):
    if conflicted:
        return [f"Merge base into head now; conflicts in: {', '.join(conflict_files)}"]
    if early_score >= 0.5:
        return ["High-risk files in flight; sync with base often"]
    return []


def last_changed_by(repo, merge_base, base, files):
    out = {}
    for f in files:
        res = git(repo, "log", "-1", "--format=%an", f"{merge_base}..{base}", "--", f)
        out[f] = res.stdout.strip() or "no changes since divergence"
    return out


def check_pair(gd, base, head, history, models, authors=10):
    p1, p2 = resolve(gd, base, head)
    mb = merge_base(gd, p1, p2)
    feats = compute_pair_features(gd, p1, p2, history, base=mb)
    conflicted, files = replay(gd, p1, p2)
    table = file_table(feats["overlap_files"], history)
    changed = last_changed_by(gd, mb, p1, table["file"].head(authors))
    table["last_changed_by"] = table["file"].map(changed).fillna("")
    early, full = (float(score(models[k], feats)[0]) for k in ("early", "full"))
    return dict(base=base, head=head, feats=feats, conflicted=conflicted, files=files, table=table,
                early=early, full=full, status=status(conflicted, early),
                recommendations=recommendations(conflicted, files, early))
