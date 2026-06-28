<#
.SYNOPSIS
  Optional heavy 3-seed training/evaluation for M3Net and CMERC.

.USAGE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_multiseed_required.ps1

.NOTES
  This is intentionally separate from run_required_experiments.ps1 because
  CMERC 40-epoch training is expensive. CAST three-seed results already exist.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [int[]]$Seeds = @(67137, 1475, 2026),
    [switch]$SkipM3Net,
    [switch]$SkipCmerc,
    [switch]$UseCuda
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$CmercRoot = Join-Path $Root "CMERC"
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\multiseed_logs\$RunStamp"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string[]]$Arguments,
        [string]$WorkDir = $Root,
        [string[]]$ExpectedArtifacts = @(),
        [string]$CompletionReport = "",
        [int]$ExpectedEpoch = 0
    )
    $safe = ($Name -replace "[^\w\.-]+", "_")
    $log = Join-Path $LogRoot "$safe.log"
    Write-Host "START $Name"
    Push-Location $WorkDir
    $oldErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $PythonExe -u @Arguments 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Write-Host $line
            Add-Content -LiteralPath $log -Value $line -Encoding UTF8
        }
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $oldErrorActionPreference
        Pop-Location
    }
    if ($exitCode -ne 0) {
        $artifactsOk = $true
        foreach ($artifact in $ExpectedArtifacts) {
            $artifactPath = $artifact
            if (-not [System.IO.Path]::IsPathRooted($artifactPath)) {
                $artifactPath = Join-Path $WorkDir $artifactPath
            }
            if (-not (Test-Path -LiteralPath $artifactPath)) {
                $artifactsOk = $false
            }
        }

        $completionOk = $true
        if (-not [string]::IsNullOrWhiteSpace($CompletionReport)) {
            $reportPath = $CompletionReport
            if (-not [System.IO.Path]::IsPathRooted($reportPath)) {
                $reportPath = Join-Path $WorkDir $reportPath
            }
            if (-not (Test-Path -LiteralPath $reportPath)) {
                $completionOk = $false
            }
            elseif ($ExpectedEpoch -gt 0) {
                try {
                    $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
                    $completionOk = [int]$report.epoch -ge $ExpectedEpoch
                }
                catch {
                    $completionOk = $false
                }
            }
        }

        if ($ExpectedArtifacts.Count -gt 0 -and $artifactsOk -and $completionOk) {
            Write-Warning "$Name exited with code $exitCode, but expected artifacts are complete. Continuing. log=$log"
            return
        }
        throw "$Name failed with exit code $exitCode. log=$log"
    }
    Write-Host "DONE  $Name"
}

$NoCudaEvalArg = @()
$NoCudaTrainArg = @()
if (-not $UseCuda) {
    $NoCudaEvalArg = @("--no-cuda")
    $NoCudaTrainArg = @("--no-cuda")
}

foreach ($seed in $Seeds) {
    $m3Run = "runs\m3net_meld_seed$seed"
    if (-not $SkipM3Net) {
        Invoke-PythonStep "m3net_train_seed_$seed" (@(
            "train.py",
            "--base-model", "GRU",
            "--dropout", "0.4",
            "--lr", "0.0001",
            "--batch-size", "16",
            "--graph_type", "hyper",
            "--epochs", "15",
            "--graph_construct", "direct",
            "--multi_modal",
            "--mm_fusion_mthd", "concat_DHT",
            "--modals", "avl",
            "--Dataset", "MELD",
            "--norm", "BN",
            "--num_L", "3",
            "--num_K", "3",
            "--num-workers", "0",
            "--seed", "$seed",
            "--output-dir", $m3Run
        ) + $NoCudaTrainArg) -ExpectedArtifacts @(
            "$m3Run\best_m3net.pt",
            "$m3Run\best_report.json",
            "$m3Run\last_m3net.pt"
        ) -CompletionReport "$m3Run\last_epoch_report.json" -ExpectedEpoch 15

        Invoke-PythonStep "m3net_eval_seed_$seed" (@(
            "eval_conflict_protocol.py",
            "--model-kind", "m3net",
            "--code-root", ".",
            "--checkpoint", "$m3Run\best_m3net.pt",
            "--output-dir", "runs\eval_m3net_seed$seed",
            "--protocols", "clean,seen,unseen,stress",
            "--batch-size", "16",
            "--strict-load"
        ) + $NoCudaEvalArg)
    }

    if (-not $SkipCmerc) {
        $cmRun = "runs\cmerc_meld_seed$seed"
        Invoke-PythonStep "cmerc_train_seed_$seed" (@(
            "train_cm.py",
            "--base-model", "GRU",
            "--dropout", "0.4",
            "--lr", "0.0001",
            "--batch-size", "16",
            "--graph_type", "hyper",
            "--epochs", "40",
            "--graph_construct", "direct",
            "--multi_modal",
            "--mm_fusion_mthd", "concat_DHT",
            "--modals", "avl",
            "--Dataset", "MELD",
            "--norm", "BN",
            "--num_L", "3",
            "--num_K", "3",
            "--seed", "$seed",
            "--calibrate",
            "--rank_coff", "0.002",
            "--contrastlearning",
            "--mscl_coff", "0.15",
            "--cscl_coff", "0.15",
            "--courselearning",
            "--epoch_ratio", "0.4",
            "--scheduler_steps", "1",
            "--num-workers", "0",
            "--output-dir", $cmRun
        ) + $NoCudaTrainArg) $CmercRoot -ExpectedArtifacts @(
            "$cmRun\best_cmerc.pt",
            "$cmRun\best_report.json",
            "$cmRun\last_cmerc.pt"
        ) -CompletionReport "$cmRun\last_epoch_report.json" -ExpectedEpoch 40

        Invoke-PythonStep "cmerc_eval_seed_$seed" (@(
            "eval_conflict_protocol.py",
            "--model-kind", "cmerc",
            "--code-root", "CMERC",
            "--checkpoint", "CMERC\$cmRun\best_cmerc.pt",
            "--output-dir", "runs\eval_cmerc_bestf1_seed$seed",
            "--protocols", "clean,seen,unseen,stress",
            "--batch-size", "16",
            "--strict-load"
        ) + $NoCudaEvalArg)
    }
}

Invoke-PythonStep "rebuild_required_artifacts" (@(
    "scripts\build_required_experiment_artifacts.py",
    "--batch-size", "16"
) + $NoCudaEvalArg)

Write-Host "Logs: $LogRoot"
