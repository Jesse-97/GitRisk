import argparse
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gitrisk import MODELS_DIR

FULL = [
    "days_since_divergence",
    "files_changed_1", "files_changed_2",
    "lines_added_1", "lines_added_2",
    "lines_deleted_1", "lines_deleted_2",
    "commits_1", "commits_2",
    "authors_1", "authors_2",
    "n_overlap_files", "n_overlap_dirs",
    "min_hunk_distance", "n_overlapping_hunks",
    "hist_max_past_conflicts", "hist_sum_past_conflicts", "hist_max_conflict_rate",
]
EARLY = [c for c in FULL if c not in ("min_hunk_distance", "n_overlapping_hunks")]
NO_OVERLAP_DISTANCE = 10000

SURFACE, INK, INK_2, GRID, BAR = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#2a78d6"


def check_features(cols):
    leaks = [c for c in cols if "conflict" in c and not c.startswith("hist_")]
    if leaks:
        raise ValueError(f"label-derived columns in feature set: {leaks}")


def load(path):
    df = pd.read_parquet(path)
    missing = [c for c in FULL if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing}")
    for cols in (FULL, EARLY):
        check_features(cols)
    return df


def time_split(df, frac=0.8):
    df = df.sort_values("commit_date", kind="stable", ignore_index=True)
    cut = int(len(df) * frac)
    dates = df["commit_date"]
    while 0 < cut < len(df) and dates[cut] == dates[cut - 1]:
        cut += 1
    return df.iloc[:cut], df.iloc[cut:]


def logreg_matrix(df):
    X = df[FULL].copy()
    X["min_hunk_distance"] = X["min_hunk_distance"].fillna(NO_OVERLAP_DISTANCE)
    X["has_overlap"] = (X["n_overlap_files"] > 0).astype(int)
    check_features(X.columns)
    return X


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                          is_unbalance=True, random_state=0, verbose=-1)


def evaluate(y, score, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"PR-AUC": average_precision_score(y, score),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def plot_importance(model, cols, title, path):
    imp = pd.Series(model.booster_.feature_importance("gain"), index=cols).sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.barh(imp.index, imp.values, height=0.6, color=BAR)
    top = imp.max() or 1
    for y, v in enumerate(imp.values):
        ax.text(v + top * 0.01, y, f"{v:,.0f}", va="center", fontsize=8, color=INK_2)
    ax.set_xlim(0, top * 1.15)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Total gain", fontsize=9, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def describe(name, d):
    return (f"| {name} | {len(d)} | {d.commit_date.min():%Y-%m-%d} | {d.commit_date.max():%Y-%m-%d} "
            f"| {d.conflicted.mean():.3f} |")


def write_report(path, train, test, results):
    table = pd.DataFrame(results).T
    lines = [
        "# Merge conflict model metrics", "",
        "Time split on `commit_date`: oldest 80% train, newest 20% test.", "",
        "| split | merges | from | to | conflict rate |", "|---|---|---|---|---|",
        describe("train", train), describe("test", test), "",
        f"FULL ({len(FULL)}): {', '.join(FULL)}", "",
        "EARLY: FULL minus min_hunk_distance, n_overlapping_hunks", "",
        "Rules (`rule_*`) have no score, so their PR-AUC is computed from the binary prediction. "
        "Precision, recall, F1 and the confusion counts use threshold 0.5.", "",
        "| model | PR-AUC | precision | recall | F1 | tp | fp | fn | tn |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in table.iterrows():
        lines.append(f"| {name} | {r['PR-AUC']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['F1']:.3f} "
                     f"| {int(r.tp)} | {int(r.fp)} | {int(r.fn)} | {int(r.tn)} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines[-len(table) - 2:])


def train(df, reports="reports", models=MODELS_DIR):
    os.makedirs(reports, exist_ok=True)
    os.makedirs(models, exist_ok=True)
    tr, te = time_split(df)
    ytr, yte = tr.conflicted.astype(int), te.conflicted.astype(int)
    print(f"train {len(tr)}, test {len(te)}, test conflict rate {yte.mean():.3f}")

    results = {}
    for name, col in (("rule_files", "n_overlap_files"), ("rule_hunks", "n_overlapping_hunks")):
        pred = (te[col] > 0).astype(int)
        results[name] = evaluate(yte, pred, pred)

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    lr.fit(logreg_matrix(tr), ytr)
    p = lr.predict_proba(logreg_matrix(te))[:, 1]
    results["logreg_full"] = evaluate(yte, p, (p >= 0.5).astype(int))

    for name, cols in (("lgbm_full", FULL), ("lgbm_early", EARLY)):
        clf = lgbm().fit(tr[cols], ytr)
        p = clf.predict_proba(te[cols])[:, 1]
        results[name] = evaluate(yte, p, (p >= 0.5).astype(int))
        joblib.dump({"model": clf, "features": cols}, os.path.join(models, f"{name}.joblib"))
        plot_importance(clf, cols, f"Feature importance (gain): {name}",
                        os.path.join(reports, f"importance_{name}.png"))

    print(write_report(os.path.join(reports, "metrics.md"), tr, te, results))
    write_metrics(os.path.join(models, "metrics.json"), te, results)
    return results


def write_metrics(path, test, results):
    data = {"test": {"merges": len(test), "from": f"{test.commit_date.min():%Y-%m-%d}",
                     "to": f"{test.commit_date.max():%Y-%m-%d}", "conflict_rate": round(test.conflicted.mean(), 3)},
            "models": {name: {k: round(float(r[k]), 3) for k in ("PR-AUC", "precision", "recall", "F1")}
                       for name, r in results.items()}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main(argv=None):
    p = argparse.ArgumentParser(description="Train and compare conflict models.")
    p.add_argument("features")
    p.add_argument("--reports", default="reports")
    p.add_argument("--models", default=str(MODELS_DIR))
    a = p.parse_args(argv)
    train(load(a.features), a.reports, a.models)


if __name__ == "__main__":
    main()
