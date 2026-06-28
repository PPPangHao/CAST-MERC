<#
.SYNOPSIS
  Run the IEMOCAP validation experiments for CAST-MERC.

.NOTES
  This script runs the first-priority IEMOCAP comparison:
  M3Net / CMERC / CAST / CAST+CIR-damp under clean, seen-conflict,
  and unseen-conflict protocols. It uses pre-extracted M3Net-style
  IEMOCAP feature pickles already present in MELD_features/.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [string]$IemocapRoot = "D:\LNNU\idea2\Dataset\IEMOCAP_full_release",
    [int]$Seed = 1475,
    [int]$BaselineEpochs = 60,
    [int]$CastEpochs = 15,
    [int]$BatchSize = 4,
    [switch]$SkipTraining,
    [switch]$NoCuda
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$CmercRoot = Join-Path $Root "CMERC"
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\iemocap_logs\$RunStamp"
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

$NoCudaArg = @()
if ($NoCuda) {
    $NoCudaArg = @("--no-cuda")
}

$FeaturePickle = "MELD_features\IEMOCAP_features.pkl"
$RobertaPickle = "MELD_features\iemocap_features_roberta.pkl"
$Seen = "text_swap,audio_swap,visual_swap,dropout,noise"
$Unseen = "emotion_opposite_swap,context,multi"

Invoke-PythonStep "00_compile" @(
    "-m", "py_compile",
    "dataloader.py",
    "cast_data.py",
    "eval_conflict_protocol.py",
    "train.py",
    "train_cast.py",
    "CMERC\train_cm.py",
    "scripts\build_iemocap_experiment_artifacts.py"
)

if (-not $SkipTraining) {
    $m3Run = "runs\iemocap_m3net_seed$Seed"
    Invoke-PythonStep "01_train_m3net" (@(
        "train.py",
        "--base-model", "GRU",
        "--dropout", "0.4",
        "--lr", "0.0001",
        "--batch-size", "$BatchSize",
        "--graph_type", "hyper",
        "--epochs", "$BaselineEpochs",
        "--graph_construct", "direct",
        "--multi_modal",
        "--mm_fusion_mthd", "concat_DHT",
        "--modals", "avl",
        "--Dataset", "IEMOCAP",
        "--norm", "BN",
        "--num_L", "3",
        "--num_K", "3",
        "--num-workers", "0",
        "--seed", "$Seed",
        "--output-dir", $m3Run
    ) + $NoCudaArg) -ExpectedArtifacts @(
        "$m3Run\best_m3net.pt",
        "$m3Run\best_report.json",
        "$m3Run\last_m3net.pt"
    ) -CompletionReport "$m3Run\last_epoch_report.json" -ExpectedEpoch $BaselineEpochs

    $cmRun = "runs\iemocap_cmerc_seed$Seed"
    Invoke-PythonStep "02_train_cmerc" (@(
        "train_cm.py",
        "--base-model", "GRU",
        "--dropout", "0.4",
        "--lr", "0.0001",
        "--batch-size", "$BatchSize",
        "--graph_type", "hyper",
        "--epochs", "$BaselineEpochs",
        "--graph_construct", "direct",
        "--multi_modal",
        "--mm_fusion_mthd", "concat_DHT",
        "--modals", "avl",
        "--Dataset", "IEMOCAP",
        "--norm", "BN",
        "--num_L", "3",
        "--num_K", "3",
        "--seed", "$Seed",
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
    ) + $NoCudaArg) $CmercRoot -ExpectedArtifacts @(
        "$cmRun\best_cmerc.pt",
        "$cmRun\best_report.json",
        "$cmRun\last_cmerc.pt"
    ) -CompletionReport "$cmRun\last_epoch_report.json" -ExpectedEpoch $BaselineEpochs

    Invoke-PythonStep "03_train_cast" (@(
        "train_cast.py",
        "--Dataset", "IEMOCAP",
        "--dataset_root", $IemocapRoot,
        "--feature_pickle", $FeaturePickle,
        "--roberta_pickle", $RobertaPickle,
        "--feature_mode", "m3net",
        "--require_m3net_features",
        "--raw_audio_dim", "1582",
        "--raw_visual_dim", "342",
        "--raw_text_dim", "1024",
        "--n_classes", "6",
        "--stage", "cast",
        "--epochs", "$CastEpochs",
        "--batch_size", "$BatchSize",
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
        "--conflict_types", $Seen,
        "--seen_eval_conflicts", $Seen,
        "--unseen_eval_conflicts", $Unseen,
        "--output_dir", "runs\iemocap_cast_seed$Seed",
        "--num_workers", "0",
        "--seed", "$Seed"
    ) + $NoCudaArg) -ExpectedArtifacts @(
        "runs\iemocap_cast_seed$Seed\best_cast.pt",
        "runs\iemocap_cast_seed$Seed\test_clean_report.json",
        "runs\iemocap_cast_seed$Seed\test_seen_conflict_report.json",
        "runs\iemocap_cast_seed$Seed\test_unseen_conflict_report.json"
    )
}

Invoke-PythonStep "04_eval_m3net" (@(
    "eval_conflict_protocol.py",
    "--model-kind", "m3net",
    "--code-root", ".",
    "--checkpoint", "runs\iemocap_m3net_seed$Seed\best_m3net.pt",
    "--feature-pickle", $FeaturePickle,
    "--roberta-pickle", $RobertaPickle,
    "--Dataset", "IEMOCAP",
    "--output-dir", "runs\iemocap_eval_m3net_seed$Seed",
    "--protocols", "clean,seen,unseen",
    "--batch-size", "$BatchSize",
    "--strict-load"
) + $NoCudaArg)

Invoke-PythonStep "05_eval_cmerc" (@(
    "eval_conflict_protocol.py",
    "--model-kind", "cmerc",
    "--code-root", "CMERC",
    "--checkpoint", "CMERC\runs\iemocap_cmerc_seed$Seed\best_cmerc.pt",
    "--feature-pickle", $FeaturePickle,
    "--roberta-pickle", $RobertaPickle,
    "--Dataset", "IEMOCAP",
    "--output-dir", "runs\iemocap_eval_cmerc_seed$Seed",
    "--protocols", "clean,seen,unseen",
    "--batch-size", "$BatchSize",
    "--strict-load"
) + $NoCudaArg)

Invoke-PythonStep "06_eval_cast_gamma03" (@(
    "train_cast.py",
    "--eval_only",
    "--checkpoint", "runs\iemocap_cast_seed$Seed\best_cast.pt",
    "--Dataset", "IEMOCAP",
    "--dataset_root", $IemocapRoot,
    "--feature_pickle", $FeaturePickle,
    "--roberta_pickle", $RobertaPickle,
    "--feature_mode", "m3net",
    "--require_m3net_features",
    "--raw_audio_dim", "1582",
    "--raw_visual_dim", "342",
    "--raw_text_dim", "1024",
    "--n_classes", "6",
    "--batch_size", "$BatchSize",
    "--conflict_temp_gamma", "0.3",
    "--seen_eval_conflicts", $Seen,
    "--unseen_eval_conflicts", $Unseen,
    "--output_dir", "runs\iemocap_cast_seed${Seed}_gamma0.3",
    "--num_workers", "0",
    "--seed", "$Seed"
) + $NoCudaArg)

Invoke-PythonStep "07_build_artifacts" @(
    "scripts\build_iemocap_experiment_artifacts.py",
    "--seed", "$Seed"
)

Write-Host "Logs: $LogRoot"
Write-Host "IEMOCAP required results: $Root\experiments\iemocap_required"
