<#
.SYNOPSIS
  Reproduce the current revision MELD tables from fixed-manifest evaluation.

.USAGE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_revision_experiments.ps1
  powershell -ExecutionPolicy Bypass -File .\scripts\run_revision_experiments.ps1 -SkipEval

.NOTES
  This script is intentionally separate from D:\LNNU\CAST-MECR\scripts\run_all_experiments.ps1.
  The old script reproduces archived own-path runs; this one reproduces the current paper's
  development-selected and fixed-manifest revision results under revision_runs/.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\deIl\miniconda3\envs\py312\python.exe",
    [string]$PaperRoot = "",
    [switch]$NoCuda,
    [switch]$SkipEval,
    [switch]$CompilePaper
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($PaperRoot)) {
    $PaperRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$PaperRoot = (Resolve-Path -LiteralPath $PaperRoot).Path
$ProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PaperRoot "..\..")).Path
$RevisionScript = Join-Path $PaperRoot "scripts\evaluate_revision_protocol.py"
$CheckScript = Join-Path $PaperRoot "scripts\check_revision_results_against_paper.py"
$Figure3Script = Join-Path $PaperRoot "tomm_submission_package\make_fig2_matplotlib.py"
$Figure4Script = Join-Path $PaperRoot "tomm_submission_package\make_fig4_matplotlib.py"
$RevisionRoot = Join-Path $PaperRoot "revision_runs"
$ManifestDir = Join-Path $RevisionRoot "manifests"
$SeenManifest = Join-Path $ManifestDir "seen_meld_2026_cast_strict.jsonl"
$UnseenManifest = Join-Path $ManifestDir "unseen_meld_2026_cast_strict.jsonl"
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $RevisionRoot "logs\$RunStamp"

New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
New-Item -ItemType Directory -Force -Path $ManifestDir | Out-Null

$NoCudaArg = @()
if ($NoCuda) {
    $NoCudaArg = @("--no-cuda")
}

function Write-Stage {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -LiteralPath (Join-Path $LogRoot "run_revision.log") -Value $line -Encoding UTF8
}

function Convert-StepName {
    param([string]$Name)
    return ($Name -replace "[^\w\.-]+", "_")
}

function Assert-Path {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Required path is missing: $Path"
    }
}

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string[]]$Arguments,
        [string]$WorkDir = $PaperRoot,
        [string[]]$RequiredPaths = @()
    )
    $safeName = Convert-StepName $Name
    $log = Join-Path $LogRoot "$safeName.log"
    $argv = Join-Path $LogRoot "$safeName.argv.txt"
    Set-Content -LiteralPath $argv -Value (($PythonExe, $Arguments) -join " ") -Encoding UTF8

    Write-Stage "START $Name"
    Push-Location $WorkDir
    try {
        & $PythonExe -u @Arguments 2>&1 | Tee-Object -FilePath $log
        $exitCode = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    if ($exitCode -ne 0) {
        throw "$Name failed with exit code $exitCode. log=$log"
    }
    foreach ($path in $RequiredPaths) {
        Assert-Path $path
    }
    Write-Stage "DONE  $Name"
}

function Eval-Revision {
    param(
        [string]$Name,
        [string]$ModelKind,
        [string]$Checkpoint,
        [string]$CodeRoot,
        [string]$OutputDir,
        [double]$Gamma = 0.0,
        [switch]$StrictLoad
    )

    $args = @(
        $RevisionScript,
        "eval",
        "--model-kind", $ModelKind,
        "--checkpoint", $Checkpoint,
        "--code-root", $CodeRoot,
        "--output-dir", $OutputDir,
        "--protocols", "clean,seen,unseen",
        "--seen-manifest", $SeenManifest,
        "--unseen-manifest", $UnseenManifest,
        "--batch-size", "16",
        "--seed", "2026",
        "--conflict-temp-gamma", "$Gamma"
    ) + $NoCudaArg
    if ($StrictLoad) {
        $args += "--strict-load"
    }

    Invoke-PythonStep `
        -Name $Name `
        -Arguments $args `
        -WorkDir $PaperRoot `
        -RequiredPaths @((Join-Path $OutputDir "summary.json"))
}

Write-Stage "Paper root: $PaperRoot"
Write-Stage "Project root: $ProjectRoot"
Write-Stage "Logs: $LogRoot"

Assert-Path $PythonExe
Assert-Path $RevisionScript
Assert-Path $CheckScript

Invoke-PythonStep "00_compile_revision_scripts" @(
    "-m", "py_compile",
    $RevisionScript,
    $CheckScript,
    $Figure3Script,
    $Figure4Script
)

if (-not (Test-Path -LiteralPath $SeenManifest)) {
    Invoke-PythonStep "01_emit_seen_manifest" @(
        $RevisionScript,
        "emit-manifest",
        "--source-rows", (Join-Path $ProjectRoot "runs\cast_m3net_robust_eta5_seed2026\test_seen_conflict.jsonl"),
        "--output-manifest", $SeenManifest
    )
}
else {
    Write-Stage "SKIP  seen manifest exists"
}

if (-not (Test-Path -LiteralPath $UnseenManifest)) {
    Invoke-PythonStep "02_emit_unseen_manifest" @(
        $RevisionScript,
        "emit-manifest",
        "--source-rows", (Join-Path $ProjectRoot "runs\cast_m3net_robust_eta5_seed2026\test_unseen_conflict.jsonl"),
        "--output-manifest", $UnseenManifest
    )
}
else {
    Write-Stage "SKIP  unseen manifest exists"
}

if (-not $SkipEval) {
    Eval-Revision `
        -Name "10_eval_m3net_devselect_fixed_seen" `
        -ModelKind "m3net" `
        -Checkpoint (Join-Path $RevisionRoot "m3net_meld_devselect_seed67137\best_m3net.pt") `
        -CodeRoot $ProjectRoot `
        -OutputDir (Join-Path $RevisionRoot "eval_m3net_devselect_fixed_seen") `
        -StrictLoad

    Eval-Revision `
        -Name "11_eval_m3net_conflict_aug_fixed_seen" `
        -ModelKind "m3net" `
        -Checkpoint (Join-Path $ProjectRoot "runs\m3net_meld_conflict_aug_seed2026\best_m3net.pt") `
        -CodeRoot $ProjectRoot `
        -OutputDir (Join-Path $RevisionRoot "eval_m3net_conflict_aug_fixed_seen") `
        -StrictLoad

    Eval-Revision `
        -Name "12_eval_cmerc_devselect_fixed_seen" `
        -ModelKind "cmerc" `
        -Checkpoint (Join-Path $RevisionRoot "cmerc_meld_devselect_seed67137\best_cmerc.pt") `
        -CodeRoot (Join-Path $ProjectRoot "CMERC") `
        -OutputDir (Join-Path $RevisionRoot "eval_cmerc_devselect_fixed_seen") `
        -StrictLoad

    Eval-Revision `
        -Name "13_eval_cmerc_conflict_aug_fixed_seen" `
        -ModelKind "cmerc" `
        -Checkpoint (Join-Path $ProjectRoot "runs\supplemental_cmerc_conflict_aug_seed2026\best_cmerc.pt") `
        -CodeRoot (Join-Path $ProjectRoot "CMERC") `
        -OutputDir (Join-Path $RevisionRoot "eval_cmerc_conflict_aug_fixed_seen") `
        -StrictLoad

    Eval-Revision `
        -Name "14_eval_cast_strict_fixed_seen" `
        -ModelKind "cast" `
        -Checkpoint (Join-Path $ProjectRoot "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt") `
        -CodeRoot $ProjectRoot `
        -OutputDir (Join-Path $RevisionRoot "eval_cast_strict_fixed_seen")

    Eval-Revision `
        -Name "15_eval_cast_cirdamp_fixed_seen" `
        -ModelKind "cast" `
        -Checkpoint (Join-Path $ProjectRoot "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt") `
        -CodeRoot $ProjectRoot `
        -OutputDir (Join-Path $RevisionRoot "eval_cast_cirdamp_fixed_seen") `
        -Gamma 0.3
}
else {
    Write-Stage "SKIP  evaluation steps requested by -SkipEval"
}

Invoke-PythonStep "20_make_figure3" @($Figure3Script)
Invoke-PythonStep "21_make_figure4" @($Figure4Script)
Invoke-PythonStep "30_check_against_paper" @($CheckScript)

if ($CompilePaper) {
    Write-Stage "START compile main_tomm_combined.tex"
    Push-Location (Join-Path $PaperRoot "tomm_submission_package")
    try {
        pdflatex -interaction=nonstopmode -halt-on-error main_tomm_combined.tex | Tee-Object -FilePath (Join-Path $LogRoot "pdflatex_1.log")
        if ($LASTEXITCODE -ne 0) {
            throw "pdflatex pass 1 failed"
        }
        pdflatex -interaction=nonstopmode -halt-on-error main_tomm_combined.tex | Tee-Object -FilePath (Join-Path $LogRoot "pdflatex_2.log")
        if ($LASTEXITCODE -ne 0) {
            throw "pdflatex pass 2 failed"
        }
    }
    finally {
        Pop-Location
    }
    Write-Stage "DONE  compile main_tomm_combined.tex"
}

Write-Stage "ALL DONE"
Write-Host ""
Write-Host "Revision outputs: $RevisionRoot"
Write-Host "Logs: $LogRoot"
