#!/usr/bin/env sh
set -e
cd "$(dirname "$0")"

fail() { echo "install: $1" >&2; exit 1; }

command -v git >/dev/null || fail "git not found on PATH (need git >= 2.38)"
PY=$(command -v python3 || command -v python) || fail "python3 not found (need Python >= 3.11)"
"$PY" -c "import sys; sys.exit(sys.version_info < (3, 11))" || fail "need Python >= 3.11 (found $("$PY" --version))"

if command -v pipx >/dev/null; then
    PIPX="pipx"
elif "$PY" -m pipx --version >/dev/null 2>&1; then
    PIPX="$PY -m pipx"
else
    echo "Installing pipx..."
    "$PY" -m pip install --user --upgrade pipx || fail "could not install pipx; install it with your package manager (e.g. brew install pipx, sudo apt install pipx) and rerun"
    PIPX="$PY -m pipx"
fi

if [ "$1" = "--editable" ]; then
    $PIPX install --force --editable .
else
    $PIPX install --force .
fi
$PIPX ensurepath >/dev/null 2>&1 || true

echo
echo "Done. Open a NEW terminal, cd into any git repo and run: gitrisk"
