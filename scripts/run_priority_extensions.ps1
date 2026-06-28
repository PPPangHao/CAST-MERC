<#
.SYNOPSIS
  Run the priority CAST-MERC extension experiments requested for paper submission.

.USAGE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_priority_extensions.ps1

.NOTES
  This script reuses existing M3Net/CMERC/CAST strict checkpoints and trains only
  the missing CAST ablations. It then rebuilds source-localization tables,
  risk-coverage curves, reliability diagrams, bootstrap CIs, and ablation tables.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [string]$MeldRaw = "D:\LNNU\idea2\Dataset\MELD.Raw"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\priority_extension_logs\$RunStamp"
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
        [string[]]$Arguments
    )
    $safe = ($Name -replace "[^\w\.-]+", "_")
    $combined = Join-Path $LogRoot "$safe.combined.log"
    $argv = Join-Path $LogRoot "$safe.argv.txt"
    Set-Content -LiteralPath $argv -Value (($PythonExe, $Arguments) -join " ") -Encoding UTF8
    Write-Stage "START $Name"
    Push-Location $Root
    try {
        & $PythonExe -u @Arguments 2>&1 | Tee-Object -FilePath $combined
        $exitCode = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    if ($exitCode -ne 0) {
        throw "$Name failed with exit code $exitCode. log=$combined"
    }
    Write-Stage "DONE  $Name"
}

function BaseCastArgs {
    param([string]$OutputDir)
    return @(
        "train_cast.py",
        "--dataset_root", $MeldRaw,
        "--feature_mode", "m3net",
        "--require_m3net_features",
        "--stage", "cast",
        "--epochs", "15",
        "--batch_size", "16",
        "--router_eta", "5.0",
        "--beta", "1.5",
        "--lambda_uni", "0.3",
        "--lambda_conf", "0.8",
        "--lambda_src", "1.5",
        "--lambda_risk", "0.3",
        "--lambda_mono", "0.2",
        "--lambda_cal", "0.05",
        "--mono_margin", "0.05",
        "--clean_conflict_weight", "0.1",
        "--clean_source_weight", "0.02",
        "--source_none_weight", "0.05",
        "--conflict_prob", "1.0",
        "--conflict_severity", "0.5",
        "--conflict_types", "text_swap,audio_swap,visual_swap,dropout,noise",
        "--seen_eval_conflicts", "text_swap,audio_swap,visual_swap,dropout,noise",
        "--unseen_eval_conflicts", "emotion_opposite_swap,context,multi",
        "--output_dir", $OutputDir,
        "--num_workers", "0",
        "--seed", "2026",
        "--no_cuda"
    )
}

Write-Stage "Workspace: $Root"
Write-Stage "Logs: $LogRoot"

Invoke-PythonStep "00_compile" @(
    "-m", "py_compile",
    "model_cast.py",
    "train_cast.py",
    "test_cast.py",
    "scripts\build_extended_experiment_artifacts.py"
)

$steps = @(
    @{
        Name = "01_ablation_no_source_head"
        Args = (BaseCastArgs "runs\cast_ablation_no_source_head") + @("--no_source_head", "--lambda_src", "0", "--clean_source_weight", "0")
    },
    @{
        Name = "02_ablation_no_risk_head"
        Args = (BaseCastArgs "runs\cast_ablation_no_risk_head") + @("--no_risk_head", "--lambda_risk", "0")
    },
    @{
        Name = "03_ablation_no_router"
        Args = (BaseCastArgs "runs\cast_ablation_no_router") + @("--no_router")
    },
    @{
        Name = "04_ablation_no_mono"
        Args = (BaseCastArgs "runs\cast_ablation_no_mono") + @("--lambda_mono", "0")
    },
    @{
        Name = "05_ablation_no_cal"
        Args = (BaseCastArgs "runs\cast_ablation_no_cal") + @("--lambda_cal", "0")
    }
)

foreach ($step in $steps) {
    Invoke-PythonStep $step.Name $step.Args
}

Invoke-PythonStep "06_eval_cir_damp_gamma_0.3" @(
    "test_cast.py",
    "--checkpoint", "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt",
    "--output_dir", "runs\cast_m3net_robust_eta5_seed2026_gamma0.3",
    "--num_workers", "0",
    "--conflict_temp_gamma", "0.3",
    "--no_cuda"
)

Invoke-PythonStep "07_build_extended_artifacts" @(
    "scripts\build_extended_experiment_artifacts.py"
)

Write-Stage "ALL DONE"
Write-Host ""
Write-Host "Extended artifacts: $Root\experiments\extended"
Write-Host "Figures: $Root\Latex\pic\risk_coverage_clean.png, risk_coverage_seen.png, reliability_clean.png, reliability_seen.png"
Write-Host "Logs: $LogRoot"
