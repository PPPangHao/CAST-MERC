<#
.SYNOPSIS
  Run required post-hoc experiments for CAST-MERC paper evidence.

.USAGE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_required_experiments.ps1

.NOTES
  This script reuses completed checkpoints and runs evaluation-only experiments:
  efficiency, CMERC+CIR-damp, conflict severity sweep, source confusion,
  selective thresholds, gamma/eta sensitivity, and multi-run summaries.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [switch]$UseCuda
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\required_logs\$RunStamp"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

function Write-Stage {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -LiteralPath (Join-Path $LogRoot "run.log") -Value $line -Encoding UTF8
}

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string[]]$Arguments,
        [string]$WorkDir = $Root
    )
    $safe = ($Name -replace "[^\w\.-]+", "_")
    $log = Join-Path $LogRoot "$safe.log"
    $argv = Join-Path $LogRoot "$safe.argv.txt"
    Set-Content -LiteralPath $argv -Value (($PythonExe, $Arguments) -join " ") -Encoding UTF8
    Write-Stage "START $Name"
    Push-Location $WorkDir
    $oldErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $PythonExe -u @Arguments 2>&1 | Tee-Object -FilePath $log
        $exitCode = $LASTEXITCODE
        $ErrorActionPreference = $oldErrorActionPreference
    }
    finally {
        $ErrorActionPreference = $oldErrorActionPreference
        Pop-Location
    }
    if ($exitCode -ne 0) {
        throw "$Name failed with exit code $exitCode. log=$log"
    }
    Write-Stage "DONE  $Name"
}

$NoCudaArg = @()
if (-not $UseCuda) {
    $NoCudaArg = @("--no-cuda")
}

Write-Stage "Workspace: $Root"
Write-Stage "Logs: $LogRoot"

Invoke-PythonStep "00_compile" @(
    "-m", "py_compile",
    "eval_conflict_protocol.py",
    "test_cast.py",
    "train.py",
    "scripts\benchmark_efficiency.py",
    "scripts\build_required_experiment_artifacts.py"
)

Invoke-PythonStep "01_efficiency" (@(
    "scripts\benchmark_efficiency.py",
    "--output-dir", "experiments\required",
    "--batch-size", "16",
    "--measure-batches", "20"
) + $NoCudaArg)

Invoke-PythonStep "02_cmerc_cir_damp_gamma0.3" (@(
    "eval_conflict_protocol.py",
    "--model-kind", "cmerc",
    "--code-root", "CMERC",
    "--checkpoint", "CMERC\runs\cmerc_meld_official_seed67137\best_cmerc.pt",
    "--output-dir", "runs\eval_cmerc_bestf1_seed67137_original_gamma0.3",
    "--protocols", "clean,seen,unseen,stress",
    "--batch-size", "16",
    "--strict-load",
    "--conflict-temp-gamma", "0.3"
) + $NoCudaArg)

$Severities = @("0.25", "0.5", "0.75", "1.0")
foreach ($s in $Severities) {
    Invoke-PythonStep "03_severity_m3net_$s" (@(
        "eval_conflict_protocol.py",
        "--model-kind", "m3net",
        "--code-root", ".",
        "--checkpoint", "runs\m3net_meld_seed67137_repro\best_m3net.pt",
        "--output-dir", "runs\severity_sweep\m3net_s$s",
        "--protocols", "clean,seen,unseen",
        "--batch-size", "16",
        "--strict-load",
        "--conflict-severity", $s
    ) + $NoCudaArg)

    Invoke-PythonStep "04_severity_cmerc_$s" (@(
        "eval_conflict_protocol.py",
        "--model-kind", "cmerc",
        "--code-root", "CMERC",
        "--checkpoint", "CMERC\runs\cmerc_meld_official_seed67137\best_cmerc.pt",
        "--output-dir", "runs\severity_sweep\cmerc_s$s",
        "--protocols", "clean,seen,unseen",
        "--batch-size", "16",
        "--strict-load",
        "--conflict-severity", $s
    ) + $NoCudaArg)

    Invoke-PythonStep "05_severity_cast_$s" (@(
        "test_cast.py",
        "--checkpoint", "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt",
        "--output_dir", "runs\severity_sweep\cast_s$s",
        "--num_workers", "0",
        "--conflict_severity", $s
    ) + ($NoCudaArg -replace "--no-cuda", "--no_cuda"))

    Invoke-PythonStep "06_severity_cast_gamma_$s" (@(
        "test_cast.py",
        "--checkpoint", "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt",
        "--output_dir", "runs\severity_sweep\cast_gamma0.3_s$s",
        "--num_workers", "0",
        "--conflict_temp_gamma", "0.3",
        "--conflict_severity", $s
    ) + ($NoCudaArg -replace "--no-cuda", "--no_cuda"))
}

Invoke-PythonStep "07_build_required_artifacts" (@(
    "scripts\build_required_experiment_artifacts.py",
    "--batch-size", "16"
) + $NoCudaArg)

Write-Stage "ALL DONE"
Write-Host ""
Write-Host "Required artifacts: $Root\experiments\required"
Write-Host "Logs: $LogRoot"
