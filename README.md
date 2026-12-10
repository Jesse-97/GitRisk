# GitRisk

Predict merge conflict risk for the branches of any git repo. `gitrisk` replays the repo's past merges to learn which files tend to conflict, then scores every branch against your base branch with a LightGBM model trained on git/git.

## Install

Needs **Python 3.11+** and **git 2.38+** on PATH. The installer uses [pipx](https://pipx.pypa.io) (and installs it if missing), so `gitrisk` gets its own isolated environment and works from any directory.

Download or clone this repo, then from its folder:

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File install.ps1
```

```sh
# macOS / Linux
sh install.sh
```

Open a new terminal afterwards so the PATH change takes effect.

If you already have pipx, this does the same thing: `pipx install <path-to-this-folder>`, or straight from GitHub with `pipx install git+https://github.com/Jesse-97/GitRisk`.

Developing on gitrisk? Use `install.ps1 -Editable` / `sh install.sh --editable` so code changes apply without reinstalling.

Uninstall with `pipx uninstall gitrisk`.

## Use

From inside any git repo (bare or normal clone):

| command | what it prints |
|---|---|
| `gitrisk` (same as `gitrisk run`) | index status, the branch radar and the top 5 conflict hotspots, then a link to the optional dashboard at the bottom. The dashboard keeps running until you press Ctrl+C |
| `gitrisk radar` | index status and the branch radar, then exits |
| `gitrisk check <branch>` | one branch in detail: status, risk, ahead/behind, files changed on both sides with their conflict history and who last changed them on the base, and a next step |
| `gitrisk index` | builds or refreshes the index, then shows the top 10 conflict hotspots |
| `gitrisk --version` | installed version |
| `gitrisk <command> -h` | help for a command |

Every command takes an optional repo path as its last argument (default: the current directory), e.g. `gitrisk check feature ../other-repo`.

| flag | commands | meaning |
|---|---|---|
| `--base B` | run, radar, check | branch to merge into. Default: `main`/`master`, or `origin/main`/`origin/master` when your local copy is behind |
| `--open` | run | also open the dashboard in your browser |
| `--no-dashboard` | run | print the summary and exit without starting the dashboard |
| `--fetch` | all | `git fetch --all --prune` first, so remote branches are up to date |
| `--limit N` | all | how many recent merges to index (default 500). The index only grows |
| `--reindex` | all | rebuild the index from scratch |
| `--workers N` | all | parallel git processes (default 8) |

The first run on a big repo takes a while; later runs only replay new merges. The index lives in `.git/gitrisk/`.

Shallow clones aren't supported (`git fetch --unshallow` first). Repos that only squash or rebase have no merge history, so scores rely on the current diff alone.

### Reading the results

Base = the branch being merged into (side 1); head = the incoming branch (side 2).

| radar status | meaning |
|---|---|
| **Conflict now** | an exact `git merge-tree` dry run conflicts today; conflicting files are listed |
| **At risk** | merges cleanly today, but the early model scores it ≥ 0.5 because the files in flight tend to conflict |
| **OK** | clean dry run and low risk |

**Risk** is the early-warning model's score between 0 and 1. It ranks branches by risk; it is not a calibrated probability.

Dashboard tabs:
- **Branch radar**: the same table as the terminal, filled in as soon as the page opens. Pick another base or click Rescan.
- **Check a branch**: the browser version of `gitrisk check`. You can also type any ref or commit.
- **Hotspots**: the files with the most past conflicts in this repo.
- **About the model**: what the scores mean, and the model's test results.

The sidebar lets you switch repos and update the index.

## How it works

```
merge commits ──► replay with git merge-tree ──► conflict labels
      │                                                │
      └──► per-merge features (diffs, overlap, history) ┴──► LightGBM ──► risk score
```

1. **Label** (`miner/replay.py`): every past merge with exactly two parents is re-run with `git merge-tree --write-tree`. Exit code 1 = conflict, 0 = clean, anything else is skipped. GitHub PR merges (`Merge pull request…` or subjects ending in `(#N)`) are skipped because they were forced clean.
2. **Features** (`features/build.py`), all computed from data available before the merge:
   - per side since the merge base: files changed, lines added/deleted, commits, authors, plus days since divergence
   - overlap: files and directories touched by both sides, overlapping hunks, smallest distance between hunks
   - history: past conflict counts and rate for the overlapping files, from strictly earlier merges
3. **Models** (`model/train.py`): two LightGBM classifiers. **full** uses all 18 features; **early** drops the two hunk features so it can warn before edits actually collide. The split is by merge date (oldest 80% train, newest 20% test), never random.
4. **Use** (`gitrisk/`, `dashboard/`): `gitrisk index` replays the current repo's own merges to build its per-file conflict history; the bundled models then score each branch against the base.

### Results

Test set: the newest 600 merges of git/git (11% conflicted).

| model | PR-AUC | precision | recall | F1 |
|---|---|---|---|---|
| lgbm_full | 0.866 | 0.698 | 0.909 | 0.789 |
| rule: overlapping hunks | 0.600 | 0.607 | 0.985 | 0.751 |
| lgbm_early | 0.395 | 0.312 | 0.364 | 0.336 |
| logistic regression | 0.378 | 0.278 | 0.788 | 0.411 |
| rule: same files touched | 0.162 | 0.162 | 1.000 | 0.278 |

Full report and feature importances: [`reports/metrics.md`](reports/metrics.md).

### Project layout

| path | contents |
|---|---|
| `miner/` | merge listing and `merge-tree` replay (labels) |
| `features/` | per-merge feature extraction |
| `model/` | training, evaluation, report |
| `gitrisk/` | CLI, per-repo index, bundled models and their test metrics (`gitrisk/models/`) |
| `dashboard/` | Streamlit app and radar logic |
| `reports/` | metrics and feature importance plots |
| `tests/` | pytest suite on small synthetic repos |

## Development

```sh
python -m venv .venv
.venv/Scripts/activate        # or: source .venv/bin/activate
pip install -e . pytest
pytest -q
```

Retraining (on a bare clone of git/git):

```sh
git clone --bare https://github.com/git/git.git repos/git.git
python -m miner.replay repos/git.git                               # -> data/merges.parquet
python -m features.build data/merges.parquet --repo repos/git.git  # -> data/features.parquet
python -m model.train data/features.parquet                        # -> gitrisk/models/, reports/
```

The bundled models are pickled, so `pyproject.toml` pins scikit-learn to the version they were trained with. Update that pin whenever you retrain.
