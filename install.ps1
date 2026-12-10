param([switch]$Editable)

function Fail($msg) { Write-Host "install: $msg" -ForegroundColor Red; exit 1 }

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "git not found on PATH (need git >= 2.38)" }
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Fail "python not found on PATH (need Python >= 3.11)" }
python -c "import sys; sys.exit(sys.version_info < (3, 11))"
if ($LASTEXITCODE) { Fail "need Python >= 3.11 (found $(python --version))" }

python -m pipx --version *> $null
if ($LASTEXITCODE) {
    Write-Host "Installing pipx..."
    python -m pip install --user --upgrade pipx
    if ($LASTEXITCODE) { Fail "could not install pipx" }
}

$pipxArgs = @("install", "--force")
if ($Editable) { $pipxArgs += "--editable" }
python -m pipx @pipxArgs $PSScriptRoot
if ($LASTEXITCODE) { Fail "pipx install failed" }
python -m pipx ensurepath *> $null

Write-Host "`nDone. Open a NEW terminal, cd into any git repo and run: gitrisk" -ForegroundColor Green
