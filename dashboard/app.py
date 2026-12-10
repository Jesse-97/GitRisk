import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os

import pandas as pd
import streamlit as st

import gitrisk
from dashboard.logic import app_args, build_history, check_pair, choose_base, hotspots, list_branches, load_index, radar
from features.build import GitError
from gitrisk.index import index_dir, index_repo, indexed_sha, resolve_index_rev
from miner.replay import ReplayError, git_dir, repo_name

GIT_ERRORS = (GitError, ReplayError, ValueError, OSError)
ARGS = app_args(sys.argv[1:])
STATUS_COLOR = {"Conflict now": "#d64545", "At risk": "#c98a00", "OK": "#2f9e5b"}
MODEL_NAMES = {"lgbm_full": "LightGBM, full", "lgbm_early": "LightGBM, early warning (used for Risk)",
               "rule_hunks": "Rule: overlapping hunks", "logreg_full": "Logistic regression",
               "rule_files": "Rule: same files touched"}
RISK = st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0, format="%.2f",
                                       help="Early-warning model score (0-1). Not a calibrated probability.")
RATE = st.column_config.ProgressColumn("Conflict rate", min_value=0.0, max_value=1.0, format="percent")

st.set_page_config(page_title="gitrisk", page_icon="🔀", layout="wide")
st.markdown("<style>.block-container{padding-top:2.5rem;max-width:1200px}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    try:
        return gitrisk.load_models(), None
    except OSError as e:
        return None, str(e)


@st.cache_resource
def repo_index(gd, version):
    meta, features = load_index(gd)
    history, n = build_history(features) if features is not None and len(features) else ({}, 0)
    return meta, history, n


def index_version(gd):
    p = os.path.join(index_dir(gd), "meta.json")
    return os.path.getmtime(p) if os.path.exists(p) else 0


def color_status(s):
    return f"color: {STATUS_COLOR.get(s, 'inherit')}; font-weight: 600"


models, missing = load_models()
if missing:
    st.error(f"Could not load the bundled models from {gitrisk.MODELS_DIR}: {missing}")
    st.stop()

st.session_state.setdefault("repo", ARGS.repo or os.getcwd())

gd = meta = None
history, n_history, version, refs, names = {}, 0, 0, [], []
with st.sidebar:
    st.subheader("Repository")
    st.text_input("Path", key="repo", help="Bare or normal clone")
    try:
        gd = git_dir(os.path.abspath(st.session_state.repo.strip()))
    except GIT_ERRORS as e:
        st.error(f"Not a git repository: {e}")
    if gd:
        version = index_version(gd)
        meta, history, n_history = repo_index(gd, version)
        if meta:
            st.caption(f"Indexed {meta['indexed_at'][:10]} · {meta['rows']} merges · {meta['conflicts']} conflicts")
            rev, current = resolve_index_rev(gd)
            if current and current != indexed_sha(meta):
                st.warning(f"{rev} has new commits since indexing. Update the index to include them.")
            if meta["rows"] == 0:
                st.caption("No qualifying merges, so file history is empty.")
        else:
            st.warning("Not indexed yet: file conflict history is empty.")
        with st.expander("Index settings", expanded=not meta):
            limit = st.number_input("Merges to index", min_value=10, max_value=20000,
                                    value=max(500, meta["limit"] if meta else 500), step=50)
            rebuild = st.checkbox("Rebuild from scratch")
            if st.button("Update index", width="stretch"):
                bar = st.progress(0.0, text="Starting")
                stages = {"replay": (0.0, "Replaying merges"), "features": (0.5, "Computing features")}

                def on_progress(stage, done, total):
                    start, label = stages[stage]
                    bar.progress(min(1.0, start + 0.5 * done / max(total, 1)), text=f"{label} {done}/{total}")

                try:
                    index_repo(os.path.abspath(st.session_state.repo.strip()), int(limit), progress=on_progress,
                               reindex=rebuild)
                    st.rerun()
                except GIT_ERRORS as e:
                    st.error(f"Indexing failed: {e}")
        try:
            refs = list_branches(gd)
            names = [r["name"] for r in refs]
        except GIT_ERRORS as e:
            st.error(f"Could not list branches: {e}")

base_note = None
base0 = ""
if gd and refs:
    if ARGS.base in names and st.session_state.get("repo_gd") is None:
        base0 = ARGS.base
    else:
        try:
            base0, base_note = choose_base(gd, refs)
        except GIT_ERRORS:
            base0 = names[0]
if st.session_state.get("repo_gd") != gd:
    st.session_state.update(repo_gd=gd, base=base0, head=next((n for n in names if n != base0), base0),
                            radar_base=base0, result=None, radar=None)

st.title(repo_name(gd) if gd else "gitrisk")
st.caption("Merge conflict risk for every branch · base = the branch merged into, head = the incoming branch")

if not gd or not names:
    st.info("Choose a git repository with branches in the sidebar.")
    st.stop()

tab_radar, tab_check, tab_hot, tab_about = st.tabs(["Branch radar", "Check a branch", "Hotspots", "About the model"])

with tab_radar:
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    rb = c1.selectbox("Base branch", names, key="radar_base", help="The branch everything is merged into")
    rescan = c2.button("Rescan", width="stretch")
    if base_note and rb == base0:
        st.caption(base_note)
    key = (gd, rb, tuple((r["name"], r["sha"]) for r in refs), version)
    res = st.session_state.get("radar")
    if rescan or not res or res[0] != key:
        bar = st.progress(0.0, text="Scanning branches")
        try:
            res = st.session_state.radar = (key, radar(
                gd, rb, refs, history, models,
                progress=lambda d, t: bar.progress(d / t, text=f"Scanned {d}/{t} branches")))
        except GIT_ERRORS as e:
            res = None
            st.error(f"Git error: {e}")
        bar.empty()
    if res:
        table, nothing, errors, truncated = res[1]
        counts = table["status"].value_counts()
        m = st.columns(4)
        m[0].metric("Conflict now", counts.get("Conflict now", 0), border=True,
                    help="An exact git merge-tree dry run conflicts today")
        m[1].metric("At risk", counts.get("At risk", 0), border=True,
                    help="Merges cleanly today, but the files in flight tend to conflict (Risk >= 0.5)")
        m[2].metric("OK", counts.get("OK", 0), border=True)
        m[3].metric("Nothing to merge", len(nothing), border=True, help="No commits ahead of the base")
        if table.empty:
            st.success("No branches with commits ahead of the base.")
        else:
            cols = ["branch", "status", "early risk score", "conflicting files", "ahead", "behind"]
            if table["same commit as"].astype(bool).any():
                cols.append("same commit as")
            st.dataframe(table[cols].style.map(color_status, subset=["status"]), hide_index=True, width="stretch",
                         column_config={"branch": "Branch", "status": "Status", "early risk score": RISK,
                                        "conflicting files": "Conflicting files", "ahead": "Ahead",
                                        "behind": "Behind", "same commit as": "Same commit as"})
        if truncated:
            st.caption(f"Only the 50 most recently updated branches were scanned ({truncated} more skipped).")
        if nothing:
            with st.expander(f"Nothing to merge ({len(nothing)})"):
                st.write("\n".join(f"- {n}" for n in nothing))
        if errors:
            with st.expander(f"Could not scan ({len(errors)})"):
                for b, msg in errors:
                    st.write(f"- **{b}**: {msg}")


def options_with(current):
    return names + [v for v in current if v and v not in names]


with tab_check:
    with st.form("pair", border=False):
        b1, b2, b3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        b1.selectbox("Base (merged into)", options_with([st.session_state.base]), key="base",
                     accept_new_options=True)
        b2.selectbox("Head (incoming branch)", options_with([st.session_state.head]), key="head",
                     accept_new_options=True)
        submitted = b3.form_submit_button("Check", type="primary", width="stretch")
    if submitted:
        with st.spinner("Running git diff, log and merge-tree..."):
            try:
                st.session_state.result = check_pair(gd, (st.session_state.base or "").strip(),
                                                     (st.session_state.head or "").strip(), history, models)
            except GIT_ERRORS as e:
                st.session_state.result = None
                st.error(f"Git error: {e}")
    r = st.session_state.result
    if not r:
        st.caption("Pick a base and an incoming branch, then click Check.")
    else:
        f = r["feats"]
        if r["conflicted"]:
            st.error(f"**Conflicts now** in {len(r['files'])} file(s): " + ", ".join(f"`{x}`" for x in r["files"])
                     + "  \nMerge the base into the head branch now and resolve them.")
        elif r["early"] >= 0.5:
            st.warning("**At risk**: merges cleanly today, but these files tend to conflict. "
                       "Sync with the base often.")
        else:
            st.success("**OK**: no conflict in the exact dry run and low risk.")
        m = st.columns(4)
        m[0].metric("Risk", f"{r['early']:.2f}", border=True, help="Early-warning model score (0-1)")
        m[1].metric("Full model", f"{r['full']:.2f}", border=True,
                    help="Also uses overlapping hunks; strongest model on held-out data")
        m[2].metric("Commits since divergence", f"{f['commits_2']} head · {f['commits_1']} base", border=True)
        m[3].metric("Diverged", f"{f['days_since_divergence']:.0f} days ago", border=True)
        st.subheader("Files changed on both sides")
        if r["table"].empty:
            st.caption("None: the two branches touch different files.")
        else:
            st.dataframe(r["table"], hide_index=True, width="stretch", column_config={
                "file": "File", "past_conflicts": "Past conflicts", "past_overlaps": "Merges touching it",
                "rate": RATE, "last_changed_by": "Last changed on base by"})
            st.caption(f"{f['n_overlapping_hunks']} overlapping hunks. Conflict history from "
                       f"{n_history} indexed merges.")

with tab_hot:
    if not history:
        st.info("No merge history yet. Use **Update index** in the sidebar.")
    else:
        st.caption(f"Files that conflicted most often across {n_history} indexed merges. "
                   "Changes to these files deserve an early sync with the base.")
        st.dataframe(hotspots(history), hide_index=True, width="stretch", column_config={
            "file": "File", "past_conflicts": "Past conflicts", "past_overlaps": "Merges touching it",
            "rate": RATE})

with tab_about:
    st.markdown(
        "- **Conflict now** comes from an exact `git merge-tree` dry run, so it is never a guess.\n"
        "- **Risk** is an early-warning LightGBM score from diff sizes, files and directories touched on both "
        "sides, and how often those files conflicted in this repo's past merges.\n"
        "- The models were trained on git/git with a time split: older merges for training, the newest for "
        "testing.")
    metrics = gitrisk.load_metrics()
    if metrics:
        t = metrics["test"]
        rows = pd.DataFrame([{"Model": MODEL_NAMES.get(k, k), **v} for k, v in metrics["models"].items()])
        st.dataframe(rows.sort_values("PR-AUC", ascending=False), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in ("PR-AUC", "precision", "recall", "F1")})
        st.caption(f"Test set: {t['merges']} git/git merges from {t['from']} to {t['to']} "
                   f"({t['conflict_rate']:.0%} conflicted). PR-AUC rewards ranking real conflicts first.")
