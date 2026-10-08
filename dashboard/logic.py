import pandas as pd

from features.build import update_history
from miner.replay import git

COLS = ["file", "past_conflicts", "past_overlaps", "rate"]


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
