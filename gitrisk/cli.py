import argparse
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from dashboard.logic import build_history, choose_base, list_branches, load_index, radar
from features.build import GitError
from gitrisk import load_models
from gitrisk.index import index_repo
from miner.replay import ReplayError, git_dir

MIN_GIT = (2, 38)
COMMANDS = ("run", "radar", "index")
APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
TABLE_COLS = ["branch", "status", "early risk score", "ahead", "behind", "conflicting files", "full risk score"]
LABELS = {"replay": "Replaying merges", "features": "Computing features"}


class ToolError(Exception):
    pass


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise ToolError("git not found on PATH") from None


def parse_git_version(text):
    m = re.search(r"(\d+)\.(\d+)", text)
    if not m:
        raise ToolError(f"could not read the git version from {text.strip()!r}")
    return int(m[1]), int(m[2])


def preflight(path):
    path = os.path.abspath(path)
    found = parse_git_version(git("--version").stdout)
    if found < MIN_GIT:
        raise ToolError(f"gitrisk needs git >= {MIN_GIT[0]}.{MIN_GIT[1]} (found {found[0]}.{found[1]})")
    if git("-C", path, "rev-parse", "--git-dir").returncode != 0:
        raise ToolError(f"Not inside a git repository: {path}")
    if git("-C", path, "rev-parse", "--is-shallow-repository").stdout.strip() == "true":
        raise ToolError("This is a shallow clone; run `git fetch --unshallow` first.")
    gd = git_dir(path)
    if git("-C", path, "rev-parse", "--is-bare-repository").stdout.strip() == "true":
        return gd, gd
    return gd, os.path.normpath(git("-C", path, "rev-parse", "--show-toplevel").stdout.strip())


def fetch(root):
    print("Fetching all remotes...", flush=True)
    res = git("-C", root, "fetch", "--all", "--prune")
    if res.returncode != 0:
        last = (res.stderr.strip().splitlines() or ["unknown error"])[-1]
        print(f"warning: fetch failed ({last}); using local refs", file=sys.stderr)


def show_progress(stage, done, total):
    sys.stdout.write(f"\r{LABELS[stage]} {done}/{total}   ")
    if done == total:
        sys.stdout.write("\n")
    sys.stdout.flush()


def index(root, a):
    _, meta, status = index_repo(root, a.limit, a.workers, progress=show_progress, reindex=a.reindex, quiet=True)
    where = meta.get("index_rev", "HEAD")
    if status == "reused":
        print(f"Using existing index for {meta['name']} ({meta['rows']} merges, {meta['conflicts']} conflicts)")
    elif status == "incremental":
        print(f"Added {meta['new_rows']} new merges from {where} "
              f"({meta['rows']} total, {meta['conflicts']} conflicts)")
    else:
        print(f"Indexed {meta['rows']} merges from {where}: {meta['conflicts']} conflicts, "
              f"{meta['skipped_pr']} PR merges skipped")
    if meta["rows"] == 0:
        print("warning: no qualifying merges (e.g. a squash-merge repo); history features will be 0.")
    return meta


def print_radar(gd, base):
    refs = list_branches(gd)
    note = None
    if base and git("--git-dir", gd, "rev-parse", "--verify", "-q", f"{base}^{{commit}}").returncode:
        raise ToolError(f"Unknown base branch: {base}")
    if not base:
        base, note = choose_base(gd, refs)
    _, features = load_index(gd)
    history = build_history(features)[0] if features is not None and len(features) else {}
    table, nothing, errors, truncated = radar(gd, base, refs, history, load_models())
    print(f"\nBase: {base}")
    if note:
        print(note)
    if table.empty:
        print("No branches with commits ahead of the base.")
    else:
        fmt = {c: "{:.2f}".format for c in ("early risk score", "full risk score")}
        print(table[TABLE_COLS].to_string(index=False, formatters=fmt))
    if nothing:
        print(f"Nothing to merge: {', '.join(nothing)}")
    for b, msg in errors:
        print(f"Could not scan {b}: {msg}")
    if truncated:
        print(f"Only the 50 most recently updated branches were scanned ({truncated} more skipped).")


def free_port(start=8501):
    for port in range(start, start + 100):
        with socket.socket() as s:
            try:
                s.bind(("", port))
                return port
            except OSError:
                continue
    raise ToolError(f"no free port between {start} and {start + 99}")


def wait_healthy(url, proc, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1) as r:
                if r.read().strip() == b"ok":
                    return True
        except OSError:
            pass
        time.sleep(0.3)
    return False


def spawn(cmd):
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)


def launch(root):
    port = free_port()
    url = f"http://localhost:{port}"
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true",
           "--server.port", str(port), "--", "--repo", root]
    proc = spawn(cmd)
    try:
        if wait_healthy(url, proc):
            print(f"gitrisk dashboard: {url}  (Ctrl+C to stop)", flush=True)
            webbrowser.open(url)
        elif proc.poll() is not None:
            raise ToolError(f"the dashboard exited with code {proc.returncode}")
        else:
            print(f"The dashboard did not answer within 30 s; try {url}", flush=True)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("\nStopped.")
        return 0


def parser():
    p = argparse.ArgumentParser(prog="gitrisk", description="Merge conflict risk for the repo you are in.")
    sub = p.add_subparsers(dest="cmd")
    for name, text in (("run", "index, then open the dashboard (default)"),
                       ("radar", "index, then print the branch radar"),
                       ("index", "build or refresh the index only")):
        s = sub.add_parser(name, help=text)
        s.add_argument("path", nargs="?", default=".")
        s.add_argument("--limit", type=int, default=500)
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--reindex", action="store_true", help="rebuild the index from scratch")
        s.add_argument("--fetch", action="store_true", help="git fetch --all --prune first")
        if name == "radar":
            s.add_argument("--base")
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS + ("-h", "--help"):
        argv = ["run", *argv]
    a = parser().parse_args(argv)
    try:
        gd, root = preflight(a.path)
        if a.fetch:
            fetch(root)
        index(root, a)
        if a.cmd == "radar":
            print_radar(gd, a.base)
        elif a.cmd == "run":
            return launch(root)
    except (ToolError, GitError, ReplayError, ValueError) as e:
        print(f"gitrisk: {e}", file=sys.stderr)
        sys.exit(1)
    return 0
