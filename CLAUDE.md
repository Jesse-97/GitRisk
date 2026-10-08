# Git Merge Conflict Risk Predictor
Goal: given two branch tips (base, head), predict P(merge conflicts) and list risky files.
Stack: Python 3.11, GitPython/subprocess git, pandas, scikit-learn, LightGBM, networkx, Streamlit.
Labels: replay each historical merge commit's two parents with `git merge-tree --write-tree`; nonzero exit = conflict.
Data: primary repo git/git (bare clone), cap at most recent 3000 merges. Secondary: pallets/flask.
Only use merges with exactly 2 parents. Skip GitHub PR merges (forced clean): subject starts with "Merge pull request" OR ends with `(#N)`.
Index: `gitrisk index [path]` (bare or normal clone) writes `<git-dir>/gitrisk/{merges.parquet, features.parquet, meta.json}`. It indexes the default branch (origin/HEAD, else origin/main, origin/master, main, master, else HEAD), stored as meta index_rev/index_sha. Reused when index_sha is unchanged and limit <= meta.limit; otherwise only new merge shas are replayed and history is rebuilt; `--reindex` rebuilds. The index never shrinks. A repo with no qualifying merges gets an empty index (rows=0; history features are 0). Resolve repo paths with `miner.replay.git_dir` before any git call.
CLI: `gitrisk` (= `gitrisk run`) preflights, indexes and opens the dashboard on the current repo; `gitrisk radar [--base B]` prints the radar; `gitrisk index`. Preflight failures print one `gitrisk: ...` line and exit 1.
Models ship in `gitrisk/models/*.joblib` (load via `gitrisk.load_models()`; `model/train.py` writes there).
merge-tree exit code 1 = conflict, 0 = clean, anything else = error (log and skip, don't label).
Merge date = commit_date (committer date, UTC). Ordering, train/test split and history features use commit_date; author_date is kept but not used for splits.
Sides: side 1 = the branch being merged INTO (p1, dashboard "base"); side 2 = the incoming branch (p2, dashboard "head"). Features are side-specific (`*_1`, `*_2`), so the dashboard must keep this mapping.
RULE: features may only use data available before the merge. Per-file conflict history uses strictly earlier merges.
RULE: train/test split is by merge date, never random.
Tests: pytest, using tiny synthetic repos created in tmpdir. Run `pytest -q` before finishing any task.
Keep code minimal, no unnecessary comments.
