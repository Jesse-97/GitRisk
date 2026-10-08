import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os

import pandas as pd
import streamlit as st

import gitrisk
from dashboard.logic import (build_history, choose_base, file_table, hotspots, last_changed_by, list_branches,
                             load_index, radar, recommendations, repo_from_argv, score)
from features.build import GitError, compute_pair_features, resolve
from gitrisk.index import index_dir, index_repo, indexed_sha, resolve_index_rev
from miner.replay import ReplayError, git_dir, merge_base, replay
from model.train import time_split

EVAL_FEATURES = ROOT / "data/features.parquet"
REPORTS = ROOT / "reports"
DEFAULT_REPO = "repos/git.git"
GIT_ERRORS = (GitError, ReplayError, ValueError, OSError)
RATE = {"rate": st.column_config.NumberColumn(format="%.2f")}
SCORES = {c: st.column_config.NumberColumn(format="%.2f") for c in ("early risk score", "full risk score")}

st.set_page_config(page_title="Merge conflict risk", layout="wide")


@st.cache_resource
def load_models():
    try:
        models = gitrisk.load_models()
    except OSError as e:
        return None, str(e)
    models["features"] = pd.read_parquet(EVAL_FEATURES) if EVAL_FEATURES.exists() else None
    return models, None


@st.cache_resource
def repo_index(gd, version):
    meta, features = load_index(gd)
    history, n = build_history(features) if features is not None and len(features) else ({}, 0)
    return meta, features, history, n


@st.cache_resource
def history_before(gd, version, cutoff):
    return build_history(repo_index(gd, version)[1], before=cutoff)


def index_version(gd):
    p = os.path.join(index_dir(gd), "meta.json")
    return os.path.getmtime(p) if os.path.exists(p) else 0


def repo_path(text):
    p = Path(text.strip())
    return str(p if p.is_absolute() else ROOT / p)


models, missing = load_models()
st.title("Merge conflict risk")
st.caption("Risk scores are model ranking scores between 0 and 1, not calibrated probabilities. "
           "Base = side 1 (merged into), head = side 2 (incoming).")
if missing:
    st.error(f"Could not load the bundled models from {gitrisk.MODELS_DIR}: {missing}")
    st.stop()

st.session_state.setdefault("repo", repo_from_argv(sys.argv[1:]) or DEFAULT_REPO)

# Sidebar: repo + index
st.sidebar.header("Repository")
st.sidebar.text_input("Repo path (bare or normal clone)", key="repo")
gd = meta = None
history, n_history, version, refs, names = {}, 0, 0, [], []
try:
    gd = git_dir(repo_path(st.session_state.repo))
except GIT_ERRORS as e:
    st.sidebar.error(f"Not a git repository: {e}")

if gd:
    version = index_version(gd)
    meta, idx, history, n_history = repo_index(gd, version)
    if meta:
        st.sidebar.success(f"Indexed {meta['indexed_at'][:10]}: {meta['rows']} merges, "
                           f"{meta['conflicts']} conflicts (limit {meta['limit']})")
        rev, current = resolve_index_rev(gd)
        if current and current != indexed_sha(meta):
            st.sidebar.caption(f"{rev} moved since indexing ({indexed_sha(meta)[:10]} → {current[:10]}); "
                               "index again to add the new merges.")
        if meta["rows"] == 0:
            st.sidebar.warning("Index has no qualifying merges: history features are 0 for this repo.")
    else:
        st.sidebar.warning("Not indexed: history features are 0 for this repo.")
    limit = st.sidebar.number_input("Merges to index", min_value=10, max_value=20000, value=500, step=50)
    rebuild = st.sidebar.checkbox("Rebuild from scratch", value=False)
    if st.sidebar.button("Index repo"):
        bar = st.sidebar.progress(0.0, text="Starting")
        stages = {"replay": (0.0, "Replaying merges"), "features": (0.5, "Computing features")}

        def on_progress(stage, done, total):
            start, label = stages[stage]
            bar.progress(min(1.0, start + 0.5 * done / max(total, 1)), text=f"{label} {done}/{total}")

        try:
            index_repo(repo_path(st.session_state.repo), int(limit), progress=on_progress, reindex=rebuild)
            st.rerun()
        except GIT_ERRORS as e:
            st.sidebar.error(f"Indexing failed: {e}")
    try:
        refs = list_branches(gd)
        names = [r["name"] for r in refs]
    except GIT_ERRORS as e:
        st.sidebar.error(f"Could not list branches: {e}")

base_note = None
if gd and refs:
    try:
        base0, base_note = choose_base(gd, refs)
    except GIT_ERRORS:
        base0 = names[0]
else:
    base0 = ""
if st.session_state.get("repo_gd") != gd:
    st.session_state.update(repo_gd=gd, base=base0, head=next((n for n in names if n != base0), base0),
                            radar_base=base0, result=None, example=None, radar=None)


def use_example(row, label):
    st.session_state.update(base=row.parent1, head=row.parent2, result=None,
                            example=dict(label=label, sha=row.merge_sha, base=row.parent1, head=row.parent2,
                                         cutoff=row.commit_date, gd=gd))


def predict(base, head):
    ex = st.session_state.example
    if ex and ex["gd"] == gd and (base, head) == (ex["base"], ex["head"]):
        hist, n = history_before(gd, version, ex["cutoff"])
        note = (f"History: {n} merges with commit_date before {ex['cutoff']:%Y-%m-%d %H:%M:%S} UTC "
                f"({ex['label']} example {ex['sha'][:10]})")
    else:
        hist, n = history, n_history
        note = f"History: all {n} indexed merges" if meta else "History: none (repo not indexed)"
    p1, p2 = resolve(gd, base, head)
    mb = merge_base(gd, p1, p2)
    feats = compute_pair_features(gd, p1, p2, hist, base=mb)
    conflicted, files = replay(gd, p1, p2)
    table = file_table(feats["overlap_files"], hist)
    return dict(feats=feats, conflicted=conflicted, files=files, table=table, hist_note=note,
                early=float(score(models["early"], feats)[0]), full=float(score(models["full"], feats)[0]),
                authors=last_changed_by(gd, mb, p1, table["file"].head(3)), base=base, head=head)


def options_with(current):
    return names + [v for v in current if v and v not in names]


tab_radar, tab_predict, tab_test, tab_results, tab_hot = st.tabs(
    ["Branch radar", "Predict", "Held-out merges", "Results", "Hotspots"])

with tab_radar:
    if not gd or not names:
        st.info("Choose a git repository with branches in the sidebar.")
    else:
        rb = st.selectbox("Base branch", names, key="radar_base")
        if base_note and rb == base0:
            st.caption(base_note)
        refs_key = tuple((r["name"], r["sha"]) for r in refs)
        key = (gd, rb, refs_key, version)
        if st.button("Scan branches"):
            bar = st.progress(0.0, text="Scanning branches")
            try:
                st.session_state.radar = (key, radar(
                    gd, rb, refs, history, models,
                    progress=lambda d, t: bar.progress(d / t, text=f"Scanned {d}/{t} branches")))
            except GIT_ERRORS as e:
                st.error(f"Git error: {e}")
            bar.empty()
        res = st.session_state.get("radar")
        if res and res[0] == key:
            table, nothing, errors, truncated = res[1]
            counts = table["status"].value_counts()
            st.write(f"**{counts.get('Conflict now', 0)}** conflict now · **{counts.get('At risk', 0)}** at risk · "
                     f"**{counts.get('OK', 0)}** OK · {len(nothing)} with nothing to merge")
            st.dataframe(table, hide_index=True, width="stretch", column_config=SCORES)
            st.caption("At risk = clean today, but the early model flags these files; about 1 in 3 such flags "
                       "became real conflicts on git/git test data.")
            if truncated:
                st.caption(f"Only the 50 most recently updated branches were scanned ({truncated} more skipped).")
            with st.expander(f"Nothing to merge ({len(nothing)})", expanded=False):
                st.write("\n".join(f"- {n}" for n in nothing) or "None")
            if errors:
                with st.expander(f"Could not scan ({len(errors)})", expanded=False):
                    for b, msg in errors:
                        st.write(f"- **{b}**: {msg}")
        elif res:
            st.info("Branches, base or index changed since the last scan. Scan again.")
        else:
            st.info("Click Scan branches to score every branch against the base.")

with tab_predict:
    if not gd:
        st.info("Choose a git repository in the sidebar.")
    else:
        if idx is not None and len(idx):
            _, recent = time_split(idx)
            cands = [(recent[recent.conflicted], "conflicting", "conflicting merge"),
                     (recent[~recent.conflicted & (recent.min_hunk_distance == 0)], "clean",
                      "clean merge with overlapping hunks")]
            cols = st.columns(2)
            for col, (rows, label, text) in zip(cols, cands):
                if len(rows):
                    ex = rows.iloc[-1]
                    col.button(f"Load example: {text} ({ex.commit_date:%Y-%m-%d})",
                               on_click=use_example, args=(ex, label), key=f"ex_{label}")
        with st.form("pair"):
            b1, b2 = st.columns(2)
            b1.selectbox("Base ref (side 1, merged into)", options_with([st.session_state.base]),
                         key="base", accept_new_options=True)
            b2.selectbox("Head ref (side 2, incoming)", options_with([st.session_state.head]),
                         key="head", accept_new_options=True)
            submitted = st.form_submit_button("Predict")
        if base_note and st.session_state.base == base0:
            st.caption(base_note)

        if submitted:
            with st.spinner("Running git diff, log and merge-tree..."):
                try:
                    st.session_state.result = predict((st.session_state.base or "").strip(),
                                                      (st.session_state.head or "").strip())
                except GIT_ERRORS as e:
                    st.session_state.result = None
                    st.error(f"Git error: {e}")

        r = st.session_state.result
        if r:
            f = r["feats"]
            st.caption(f"{r['base']} ← {r['head']} · {r['hist_note']}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Early risk score", f"{r['early']:.2f}")
            m2.metric("Full risk score", f"{r['full']:.2f}")
            m3.metric("Exact git dry-run", "Conflict" if r["conflicted"] else "Clean")
            if r["conflicted"]:
                st.write("Conflicted files: " + ", ".join(f"`{x}`" for x in r["files"]))
            st.write(f"{f['commits_1']} commits on base and {f['commits_2']} on head since divergence "
                     f"({f['days_since_divergence']:.1f} days) · {f['n_overlap_files']} overlap files · "
                     f"{f['n_overlapping_hunks']} overlapping hunks")
            recs = recommendations(r["conflicted"], r["files"], r["early"])
            for rec in recs:
                (st.error if r["conflicted"] else st.warning)(rec)
            if not recs:
                st.success("No action needed: no exact conflict and early risk score below 0.5.")
            if r["authors"]:
                st.subheader("Last changed on base since divergence")
                st.dataframe(pd.DataFrame(r["authors"].items(), columns=["file", "author"]),
                             hide_index=True, width="stretch")
            st.subheader("Overlap files")
            st.dataframe(r["table"], hide_index=True, width="stretch", column_config=RATE)

test = None
if models["features"] is not None:
    _, test = time_split(models["features"])
    test = test.assign(early=score(models["early"], test), full=score(models["full"], test))

def held_out(test):
    st.caption(f"git/git evaluation set: newest 20% of merges by commit_date ({len(test)} merges), never seen "
               "in training. Scores come from stored features.")
    ordered = test.sort_values("commit_date", ascending=False)
    i = st.selectbox("Merge", ordered.index, format_func=lambda i: (
        f"{ordered.at[i, 'commit_date']:%Y-%m-%d} · {ordered.at[i, 'subject']} · "
        f"{'CONFLICT' if ordered.at[i, 'conflicted'] else 'clean'}"))
    row = test.loc[i]
    m1, m2, m3 = st.columns(3)
    m1.metric("Early risk score", f"{row.early:.2f}")
    m2.metric("Full risk score", f"{row.full:.2f}")
    m3.metric("Actual outcome", "Conflict" if row.conflicted else "Clean")
    st.write(f"Overlap files: {', '.join(row.overlap_files) or 'none'}")
    if row.conflicted:
        st.write(f"Conflicted files: {', '.join(row.conflicted_files)}")
    st.dataframe(ordered[["commit_date", "subject", "conflicted", "early", "full"]].rename(
        columns={"conflicted": "actual conflict", "early": "early risk score", "full": "full risk score"}),
        hide_index=True, width="stretch", column_config=SCORES)


with tab_test:
    if test is None:
        st.info(f"Evaluation data not found ({EVAL_FEATURES}); this tab needs the project checkout.")
    else:
        held_out(test)

with tab_results:
    if not (REPORTS / "metrics.md").exists():
        st.info(f"Reports not found ({REPORTS}); this tab needs the project checkout.")
    else:
        st.caption("Model evaluation on git/git (time split).")
        st.markdown((REPORTS / "metrics.md").read_text(encoding="utf-8"))
        i1, i2 = st.columns(2)
        i1.image(str(REPORTS / "importance_lgbm_full.png"))
        i2.image(str(REPORTS / "importance_lgbm_early.png"))

with tab_hot:
    if not history:
        st.info("No history for this repo yet. Index it from the sidebar.")
    else:
        st.caption(f"Top 20 files by past conflicts across {n_history} indexed merges of this repo.")
        st.dataframe(hotspots(history), hide_index=True, width="stretch", column_config=RATE)
