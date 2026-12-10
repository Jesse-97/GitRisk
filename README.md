# gitrisk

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

If you already have pipx, this does the same thing: `pipx install <path-to-this-folder>`, or straight from GitHub with `pipx install git+https://github.com/<owner>/git-risk`.

Developing on gitrisk? Use `install.ps1 -Editable` / `sh install.sh --editable` so code changes apply without reinstalling.

Uninstall with `pipx uninstall gitrisk`.

## Use

From inside any git repo (bare or normal clone):

| command | what it does |
|---|---|
| `gitrisk` | index the repo's merges, then open the dashboard in your browser |
| `gitrisk radar [--base main]` | print a risk table for every branch, no browser |
| `gitrisk index` | build or refresh the index only |

Options: `--fetch` (fetch all remotes first), `--limit N` (merges to index, default 500), `--reindex` (rebuild from scratch). The first run on a big repo takes a while; later runs only replay new merges. The index lives in `.git/gitrisk/`.

Shallow clones aren't supported (`git fetch --unshallow` first). Repos that only squash or rebase have no merge history, so scores rely on the current diff alone.

## Development

```sh
python -m venv .venv
.venv/Scripts/activate        # or: source .venv/bin/activate
pip install -e . pytest
pytest -q
```

Retraining (on a bare clone of git/git):

```sh
python -m miner.replay repos/git.git                          # -> data/merges.parquet
python -m features.build data/merges.parquet --repo repos/git.git  # -> data/features.parquet
python -m model.train                                         # -> gitrisk/models/, reports/
```
