import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st

from dashboard.logic import build_history, file_table, hotspots, last_changed_by, recommendations, score
from features.build import GitError, compute_pair_features, resolve
from miner.replay import ReplayError, merge_base, replay
from model.train import time_split

FILES = {
    "full": ROOT / "models/lgbm_full.joblib",
    "early": ROOT / "models/lgbm_early.joblib",
    "features": ROOT / "data/features.parquet",
}
DEFAULTS = {"repo": "repos/git.git", "base": "next", "head": "seen", "example": None, "result": None}

st.set_page_config(page_title="Merge conflict risk", layout="wide")


@st.cache_resource
def load():
    missing = [str(p.relative_to(ROOT)) for p in FILES.values() if not p.exists()]
    if missing:
        return None, missing
    features = pd.read_parquet(FILES["features"])
    history, n = build_history(features)
    return dict(full=joblib.load(FILES["full"]), early=joblib.load(FILES["early"]),
                features=features, history=history, n_history=n), []


@st.cache_resource
def history_before(cutoff):
    return build_history(load()[0]["features"], before=cutoff)


data, missing = load()
st.title("Merge conflict risk")
st.caption("Risk scores are model ranking scores between 0 and 1, not calibrated probabilities.")
if missing:
    st.error(f"Missing files: {', '.join(missing)}. Run features.build and model.train first.")
    st.stop()

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

_, test = time_split(data["features"])
test = test.assign(early=score(data["early"], test), full=score(data["full"], test))


def use_example(row, label):
    st.session_state.update(base=row.parent1, head=row.parent2, repo=DEFAULTS["repo"], result=None,
                            example=dict(label=label, sha=row.merge_sha, base=row.parent1, head=row.parent2,
                                         cutoff=row.commit_date))


def repo_path(text):
    p = Path(text)
    return str(p if p.is_absolute() else ROOT / p)


def predict(repo, base, head):
    ex = st.session_state.example
    if ex and (base, head) == (ex["base"], ex["head"]):
        history, n = history_before(ex["cutoff"])
        hist_note = f"History: {n} merges with commit_date before {ex['cutoff']:%Y-%m-%d %H:%M:%S} UTC ({ex['label']} example {ex['sha'][:10]})"
    else:
        history, n = data["history"], data["n_history"]
        hist_note = f"History: all {n} mined merges"
    p1, p2 = resolve(repo, base, head)
    mb = merge_base(repo, p1, p2)
    feats = compute_pair_features(repo, p1, p2, history, base=mb)
    conflicted, files = replay(repo, p1, p2)
    table = file_table(feats["overlap_files"], history)
    return dict(feats=feats, conflicted=conflicted, files=files, table=table, hist_note=hist_note,
                early=float(score(data["early"], feats)[0]), full=float(score(data["full"], feats)[0]),
                authors=last_changed_by(repo, mb, p1, table["file"].head(3)), base=base, head=head)


tab_predict, tab_test, tab_results, tab_hot = st.tabs(["Predict", "Held-out merges", "Results", "Hotspots"])

with tab_predict:
    conflict_ex = test[test.conflicted].iloc[-1]
    clean_ex = test[~test.conflicted & (test.min_hunk_distance == 0)].iloc[-1]
    c1, c2 = st.columns(2)
    c1.button(f"Load example: conflicting merge ({conflict_ex.commit_date:%Y-%m-%d})",
              on_click=use_example, args=(conflict_ex, "conflicting"))
    c2.button(f"Load example: clean merge with overlapping hunks ({clean_ex.commit_date:%Y-%m-%d})",
              on_click=use_example, args=(clean_ex, "clean"))

    with st.form("pair"):
        st.text_input("Repo path", key="repo")
        b1, b2 = st.columns(2)
        b1.text_input("Base ref (side 1, merged into)", key="base")
        b2.text_input("Head ref (side 2, incoming)", key="head")
        submitted = st.form_submit_button("Predict")

    if submitted:
        with st.spinner("Running git diff, log and merge-tree..."):
            try:
                st.session_state.result = predict(repo_path(st.session_state.repo),
                                                  st.session_state.base.strip(), st.session_state.head.strip())
            except (GitError, ReplayError, ValueError, OSError) as e:
                st.session_state.result = None
                st.error(f"Git error: {e}")

    r = st.session_state.result
    if r:
        f = r["feats"]
        st.caption(f"{r['base']} â† {r['head']} Â· {r['hist_note']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Early risk score", f"{r['early']:.2f}")
        m2.metric("Full risk score", f"{r['full']:.2f}")
        m3.metric("Exact git dry-run", "Conflict" if r["conflicted"] else "Clean")
        if r["conflicted"]:
            st.write("Conflicted files: " + ", ".join(f"`{x}`" for x in r["files"]))
        st.write(f"{f['commits_1']} commits on base and {f['commits_2']} on head since divergence "
                 f"({f['days_since_divergence']:.1f} days) Â· {f['n_overlap_files']} overlap files Â· "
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
        st.dataframe(r["table"], hide_index=True, width="stretch",
                     column_config={"rate": st.column_config.NumberColumn(format="%.2f")})

with tab_test:
    st.caption(f"Newest 20% of merges by commit_date ({len(test)} merges), never seen in training. "
               "Scores come from stored features.")
    ordered = test.sort_values("commit_date", ascending=False)
    idx = st.selectbox("Merge", ordered.index, format_func=lambda i: (
        f"{ordered.at[i, 'commit_date']:%Y-%m-%d} Â· {ordered.at[i, 'subject']} Â· "
        f"{'CONFLICT' if ordered.at[i, 'conflicted'] else 'clean'}"))
    row = test.loc[idx]
    m1, m2, m3 = st.columns(3)
    m1.metric("Early risk score", f"{row.early:.2f}")
    m2.metric("Full risk score", f"{row.full:.2f}")
    m3.metric("Actual outcome", "Conflict" if row.conflicted else "Clean")
    st.write(f"Overlap files: {', '.join(row.overlap_files) or 'none'}")
    if row.conflicted:
        st.write(f"Conflicted files: {', '.join(row.conflicted_files)}")
    st.dataframe(ordered[["commit_date", "subject", "conflicted", "early", "full"]].rename(
        columns={"conflicted": "actual conflict", "early": "early risk score", "full": "full risk score"}),
        hide_index=True, width="stretch")

with tab_results:
    st.markdown((ROOT / "reports/metrics.md").read_text(encoding="utf-8"))
    i1, i2 = st.columns(2)
    i1.image(str(ROOT / "reports/importance_lgbm_full.png"))
    i2.image(str(ROOT / "reports/importance_lgbm_early.png"))

with tab_hot:
    st.caption(f"Top 20 files by past conflicts across all {data['n_history']} mined merges.")
    st.dataframe(hotspots(data["history"]), hide_index=True, width="stretch",
                 column_config={"rate": st.column_config.NumberColumn(format="%.2f")})
