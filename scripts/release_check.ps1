# scripts/release_check.ps1
#
# The checks that must pass before a release, in order. It stops at the first failure. It NEVER deploys.
#
#   1. unit tests, offline profile        (keyword-rule understanding, models faked)
#   2. unit tests, production profile     (the settings the live service uses; a real model call is an error)
#   3. frontend tests and build           (skipped with -SkipFrontend)
#   4. the release gate                   (the whole-conversation evaluation against real models; skipped with -SkipGate)
#
# The gate needs a knowledge base: either the one this machine is configured for, or a stand-in with
#   -Library path\to\library.py   (a module with install(pipeline_module); see scripts/run_conversation_eval.py)
#
#   .\scripts\release_check.ps1 -Library "C:\path\real_library.py"
#   .\scripts\release_check.ps1 -SkipGate -SkipFrontend      # quick: unit tests only

param (
    [string]$Library = "",
    [int]$Repeat = 2,
    [switch]$SkipGate,
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
# The project's own Python when there is one (it has the packages the tests need), else whatever is on the path.
$Py = if (Test-Path ".venv\Scripts\python.exe") { (Resolve-Path ".venv\Scripts\python.exe").Path } else { "python" }

function Step([string]$Name, [scriptblock]$Run) {
    Write-Host ""
    Write-Host "=== $Name" -ForegroundColor Cyan
    & $Run
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Name. Nothing further was run, and nothing was deployed." -ForegroundColor Red
        exit 1
    }
    Write-Host "passed: $Name" -ForegroundColor Green
}

Step "1/4 unit tests (offline profile)" {
    $env:ECONZ_TEST_PROFILE = "offline"
    & $Py -m pytest tests -q -p no:cacheprovider
}

Step "2/4 unit tests (production profile)" {
    $env:ECONZ_TEST_PROFILE = "production"
    & $Py -m pytest tests -q -p no:cacheprovider
    $code = $LASTEXITCODE
    Remove-Item Env:ECONZ_TEST_PROFILE -ErrorAction SilentlyContinue
    $global:LASTEXITCODE = $code
}

if (-not $SkipFrontend) {
    Step "3/4 frontend tests and build" {
        $node = "C:\Program Files\nodejs"
        if (Test-Path $node) { $env:Path = "$node;$env:Path" }
        Push-Location frontend
        npm test
        $code = $LASTEXITCODE
        if ($code -eq 0) { npm run build; $code = $LASTEXITCODE }
        Pop-Location
        $global:LASTEXITCODE = $code
    }
} else { Write-Host "3/4 frontend: skipped (-SkipFrontend)" -ForegroundColor Yellow }

if (-not $SkipGate) {
    Step "4/4 release gate (whole-conversation evaluation, real models)" {
        $args = @("scripts\run_conversation_eval.py", "--repeat", $Repeat)
        if ($Library) { $args += @("--library", $Library) }
        $env:CAPABILITY_IDEAS = "true"; $env:UNDERSTANDING_MODE = "model"; $env:REVIEW_GUIDANCE = "false"
        & $Py @args
    }
} else { Write-Host "4/4 release gate: skipped (-SkipGate). A release needs it." -ForegroundColor Yellow }

Write-Host ""
Write-Host "All requested checks passed. This script does not deploy." -ForegroundColor Green
