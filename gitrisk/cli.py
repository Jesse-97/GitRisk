import argparse
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text

from dashboard.logic import build_history, check_pair, choose_base, hotspots, list_branches, load_index, radar
from features.build import GitError, run
from gitrisk import load_models
from gitrisk.index import index_repo
from miner.replay import ReplayError, git_dir, repo_name

MIN_GIT = (2, 38)
COMMANDS = ("run", "radar", "check", "index")
APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
LABELS = {"replay": "Replaying merges", "features": "Computing features"}
OVERLAP_ROWS = 15
STYLE = {"Conflict now": "bold red", "At risk": "bold yellow", "OK": "green"}
HELP = {
    "run": "terminal summary of every branch, then serve the dashboard (default)",
    "radar": "risk table for every branch against the base",
    "check": "detailed check of one branch against the base",
    "index": "build or refresh the merge history index only",
}


class ToolError(Exception):
    pass


def pkg_version():
    try:
        return version("gitrisk")
    except PackageNotFoundError:
        return "unknown"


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


def fetch(con, root):
    with con.status("Fetching all remotes..."):
        res = git("-C", root, "fetch", "--all", "--prune")
    if res.returncode != 0:
        last = (res.stderr.strip().splitlines() or ["unknown error"])[-1]
        con.print(f"[yellow]warning:[/] fetch failed ({escape(last)}); using local refs")


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def field(con, label, value):
    con.print(f"[bold]{label:<11}[/]{value}")


def index(con, root, a):
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(),
                  console=con, transient=True) as bar:
        tasks = {}

        def progress(stage, done, total):
            if stage not in tasks:
                tasks[stage] = bar.add_task(LABELS[stage], total=total)
            bar.update(tasks[stage], completed=done, total=total)

        _, meta, status = index_repo(root, a.limit, a.workers, progress=progress, reindex=a.reindex, quiet=True)
    where = escape(meta.get("index_rev", "HEAD"))
    totals = f"{plural(meta['rows'], 'merge')}, {plural(meta['conflicts'], 'conflict')}"
    if status == "reused":
        text = f"Using existing index ({totals}, from {where})"
    elif status == "incremental":
        text = f"Added {plural(meta['new_rows'], 'new merge')} from {where} ({totals})"
    else:
        text = f"Indexed {plural(meta['rows'], 'merge')} from {where}: {plural(meta['conflicts'], 'conflict')}"
        if meta["skipped_pr"]:
            text += f", {meta['skipped_pr']} PR merges skipped"
    field(con, "Index", text)
    if meta["rows"] == 0:
        con.print("[yellow]warning:[/] no qualifying merges (e.g. a squash-merge repo); history features will be 0.")
    return meta


def header(con, gd, root):
    con.print()
    con.rule(f"[bold]gitrisk[/] [dim]{pkg_version()}[/]  {escape(repo_name(gd))}", align="left")
    field(con, "Repo", escape(root))


def verify(gd, ref, what):
    if git("--git-dir", gd, "rev-parse", "--verify", "-q", f"{ref}^{{commit}}").returncode:
        raise ToolError(f"Unknown {what}: {ref}")


def pick_base(gd, refs, base):
    if base:
        verify(gd, base, "base branch")
        return base, None
    return choose_base(gd, refs)


def load_history(gd):
    _, features = load_index(gd)
    return build_history(features)[0] if features is not None and len(features) else {}


def status_text(status):
    return Text(status, style=STYLE[status])


def radar_table(table):
    aliases = table["same commit as"].astype(bool).any()
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    for name, justify in (("Branch", "left"), ("Status", "left"), ("Risk", "right"), ("Ahead", "right"),
                          ("Behind", "right"), ("Conflicting files", "left")):
        t.add_column(name, justify=justify)
    if aliases:
        t.add_column("Same commit as")
    for r in table.itertuples(index=False):
        row = [escape(r.branch), status_text(r.status), f"{r[2]:.2f}", str(r.ahead), str(r.behind),
               escape(r[5]) or "[dim]-[/]"]
        t.add_row(*row, *([escape(r[7])] if aliases else []))
    return t


def show_radar(con, gd, base, refs, history, models):
    table, nothing, errors, truncated = radar(gd, base, refs, history, models)
    con.print()
    con.rule("[bold]Branch radar[/]", align="left", style="dim")
    counts = table["status"].value_counts()
    con.print(f"[bold red]{counts.get('Conflict now', 0)} conflict now[/] · "
              f"[bold yellow]{counts.get('At risk', 0)} at risk[/] · [green]{counts.get('OK', 0)} OK[/] · "
              f"{len(nothing)} nothing to merge")
    if table.empty:
        con.print("No branches with commits ahead of the base.")
    else:
        con.print(radar_table(table))
    if nothing:
        con.print(f"[dim]Nothing to merge: {escape(', '.join(nothing))}[/]")
    for b, msg in errors:
        con.print(f"[yellow]Could not scan {escape(b)}:[/] {escape(msg)}")
    if truncated:
        con.print(f"[dim]Only the 50 most recently updated branches were scanned ({truncated} more skipped).[/]")
    con.print("[dim]Risk = early-warning model score (0-1). Conflict now = exact git merge-tree dry run.[/]")
    return table


def show_hotspots(con, history, n):
    con.print()
    con.rule(f"[bold]Conflict hotspots[/] [dim](top {n} files)[/]", align="left", style="dim")
    if not history:
        con.print("[dim]No merge history indexed for this repo yet.[/]")
        return
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    t.add_column("File")
    t.add_column("Past conflicts", justify="right")
    t.add_column("Merges touching it", justify="right")
    t.add_column("Conflict rate", justify="right")
    for r in hotspots(history, n).itertuples(index=False):
        t.add_row(escape(r.file), str(r.past_conflicts), str(r.past_overlaps), f"{r.rate:.0%}")
    con.print(t)


def show_check(con, gd, base, branch, history, models):
    verify(gd, branch, "branch")
    behind, ahead = map(int, run(gd, "rev-list", "--left-right", "--count", f"{base}...{branch}").split())
    con.print()
    con.rule(f"[bold]Check[/]  {escape(branch)} [dim]into[/] {escape(base)}", align="left", style="dim")
    if ahead == 0:
        con.print(f"Nothing to merge: {escape(branch)} has no commits that {escape(base)} doesn't already have.")
        return
    r = check_pair(gd, base, branch, history, models)
    f = r["feats"]
    status = status_text(r["status"])
    if r["conflicted"]:
        status.append(f"  (exact dry run: {plural(len(r['files']), 'conflicting file')})", style="default")
    con.print(Text(f"{'Status':<11}", style="bold") + status)
    field(con, "Risk", f"{r['early']:.2f} early-warning · {r['full']:.2f} full model")
    field(con, "Branches", f"{escape(branch)} is {plural(ahead, 'commit')} ahead and {behind} behind "
                           f"{escape(base)} · diverged {f['days_since_divergence']:.1f} days ago")
    field(con, "Overlap", f"{plural(f['n_overlap_files'], 'file')} changed on both sides · "
                          f"{plural(f['n_overlapping_hunks'], 'overlapping hunk')}")
    if r["conflicted"]:
        field(con, "Conflicts", escape(", ".join(r["files"])))
    if not r["table"].empty:
        t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
        for name, justify in (("File changed on both sides", "left"), ("Past conflicts", "right"),
                              ("Merges touching it", "right"), ("Conflict rate", "right"),
                              ("Last changed on base by", "left")):
            t.add_column(name, justify=justify)
        for x in r["table"].head(OVERLAP_ROWS).itertuples(index=False):
            t.add_row(escape(x.file), str(x.past_conflicts), str(x.past_overlaps), f"{x.rate:.0%}",
                      escape(x.last_changed_by) or "[dim]-[/]")
        con.print(t)
        if len(r["table"]) > OVERLAP_ROWS:
            con.print(f"[dim]...and {len(r['table']) - OVERLAP_ROWS} more files changed on both sides.[/]")
    for rec in r["recommendations"]:
        field(con, "Next step", escape(rec))
    if not r["recommendations"]:
        field(con, "Next step", "[green]No action needed.[/]")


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
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop(proc):
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()


def start_dashboard(root, base):
    port = free_port()
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true",
           "--server.port", str(port), "--browser.gatherUsageStats", "false",
           "--theme.primaryColor", "#2a78d6", "--", "--repo", root, *(["--base", base] if base else [])]
    return f"http://localhost:{port}", spawn(cmd)


def serve(con, url, proc, open_browser):
    try:
        con.print()
        with con.status("Starting dashboard..."):
            healthy = wait_healthy(url, proc)
        if healthy:
            con.rule(style="dim")
            con.print(f"[bold]Dashboard[/] [link={url}]{url}[/link]  [dim](optional · Ctrl+C to stop)[/]")
            if open_browser:
                webbrowser.open(url)
        elif proc.poll() is not None:
            raise ToolError(f"the dashboard exited with code {proc.returncode}")
        else:
            con.print(f"The dashboard did not answer within 30 s; try {url}")
        return proc.wait()
    except KeyboardInterrupt:
        stop(proc)
        con.print("\nStopped.")
        return 0


def parser():
    p = argparse.ArgumentParser(prog="gitrisk", description="Merge conflict risk for the repo you are in. "
                                "With no command, runs `gitrisk run`.")
    p.add_argument("--version", action="version", version=f"gitrisk {pkg_version()}")
    sub = p.add_subparsers(dest="cmd", metavar="command")
    for name, text in HELP.items():
        s = sub.add_parser(name, help=text, description=text)
        if name == "check":
            s.add_argument("branch", help="branch to check (head, merged into the base)")
        s.add_argument("path", nargs="?", default=".", help="repo path (default: current directory)")
        if name != "index":
            s.add_argument("--base", help="branch to merge into (default: main/master, or origin/<it> when "
                                          "the local copy is behind)")
        s.add_argument("--limit", type=int, default=500, help="most recent merges to index (default: 500)")
        s.add_argument("--workers", type=int, default=8, help="parallel git workers (default: 8)")
        s.add_argument("--reindex", action="store_true", help="rebuild the index from scratch")
        s.add_argument("--fetch", action="store_true", help="git fetch --all --prune first")
        if name == "run":
            s.add_argument("--open", action="store_true", help="also open the dashboard in your browser")
            s.add_argument("--no-dashboard", action="store_true", help="print the summary and exit")
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS + ("-h", "--help", "--version"):
        argv = ["run", *argv]
    a = parser().parse_args(argv)
    con = Console(highlight=False, width=None if sys.stdout.isatty() else 160)
    try:
        gd, root = preflight(a.path)
        header(con, gd, root)
        if a.fetch:
            fetch(con, root)
        index(con, root, a)
        history = load_history(gd)
        if a.cmd == "index":
            show_hotspots(con, history, 10)
            return 0
        refs = list_branches(gd)
        base, note = pick_base(gd, refs, a.base)
        field(con, "Base", escape(base) + (f"  [dim]{escape(note)}[/]" if note else ""))
        models = load_models()
        if a.cmd == "check":
            show_check(con, gd, base, a.branch, history, models)
            return 0
        proc = None
        if a.cmd == "run" and not a.no_dashboard:
            url, proc = start_dashboard(root, a.base)
        try:
            show_radar(con, gd, base, refs, history, models)
            if a.cmd == "run":
                show_hotspots(con, history, 5)
            con.print("\n[dim]Details for one branch:[/] gitrisk check <branch>")
        except BaseException:
            if proc:
                stop(proc)
            raise
        return serve(con, url, proc, a.open) if proc else 0
    except (ToolError, GitError, ReplayError, ValueError) as e:
        print(f"gitrisk: {e}", file=sys.stderr)
        sys.exit(1)
