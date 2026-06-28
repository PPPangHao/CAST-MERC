<#
.SYNOPSIS
  Long-running supplemental experiments for TOMM revision risk.

.DESCRIPTION
  Runs leave-one-conflict-type-out and cross-protocol generalization controls.
  Completed runs are skipped when their expected report already exists.

.USAGE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_supplemental_leave_one_protocols.ps1
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [string]$MeldRaw = "D:\LNNU\idea2\Dataset\MELD.Raw",
    [switch]$NoCuda,
    [int]$Epochs = 15
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\supplemental_logs\$RunStamp"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

$SeenTypes = @("text_swap", "audio_swap", "visual_swap", "dropout", "noise")
$MultimediaTypes = @(
    "audio_snr_20db",
    "audio_snr_10db",
    "audio_truncation",
    "visual_face_occlusion",
    "visual_face_missing",
    "visual_track_failure",
    "text_asr_dropout",
    "text_asr_substitution",
    "transcript_mismatch",
    "av_temporal_shift",
    "speaker_context_mismatch"
)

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
        [string]$ExpectedPath = ""
    )
    if (-not [string]::IsNullOrWhiteSpace($ExpectedPath)) {
        $resolved = if ([System.IO.Path]::IsPathRooted($ExpectedPath)) { $ExpectedPath } else { Join-Path $Root $ExpectedPath }
        if (Test-Path -LiteralPath $resolved) {
            Write-Stage "SKIP  $Name existing output: $resolved"
            return
        }
    }

    $safe = ($Name -replace "[^\w\.-]+", "_")
    $combined = Join-Path $LogRoot "$safe.combined.log"
    $argv = Join-Path $LogRoot "$safe.argv.txt"
    Set-Content -LiteralPath $argv -Value (($PythonExe, $Arguments) -join " ") -Encoding UTF8
    Write-Stage "START $Name"
    Push-Location $Root
    try {
        $oldPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $PythonExe -u @Arguments 2>&1 | Tee-Object -FilePath $combined
        $exitCode = $LASTEXITCODE
        $ErrorActionPreference = $oldPreference
    }
    finally {
        if (Get-Variable -Name oldPreference -Scope Local -ErrorAction SilentlyContinue) {
            $ErrorActionPreference = $oldPreference
        }
        Pop-Location
    }
    if ($exitCode -ne 0) {
        if (-not [string]::IsNullOrWhiteSpace($ExpectedPath)) {
            $resolvedAfter = if ([System.IO.Path]::IsPathRooted($ExpectedPath)) { $ExpectedPath } else { Join-Path $Root $ExpectedPath }
            if (Test-Path -LiteralPath $resolvedAfter) {
                Write-Stage "WARN  $Name exited with code $exitCode, but expected output exists: $resolvedAfter"
                Write-Stage "DONE  $Name"
                return
            }
        }
        throw "$Name failed with exit code $exitCode. log=$combined"
    }
    Write-Stage "DONE  $Name"
}

function Join-Types {
    param([string[]]$Types)
    return ($Types -join ",")
}

function CastBaseArgs {
    param([string]$OutputDir, [string]$TrainTypes, [string]$EvalTypes)
    $args = @(
        "train_cast.py",
        "--dataset_root", $MeldRaw,
        "--feature_mode", "m3net",
        "--require_m3net_features",
        "--stage", "cast",
        "--epochs", "$Epochs",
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
        "--conflict_types", $TrainTypes,
        "--seen_eval_conflicts", $EvalTypes,
        "--unseen_eval_conflicts", "emotion_opposite_swap,context,multi",
        "--selection_metric", "clean",
        "--output_dir", $OutputDir,
        "--num_workers", "0",
        "--seed", "2026"
    )
    if ($NoCuda) {
        $args += "--no_cuda"
    }
    return $args
}

function M3NetTrainArgs {
    param([string]$OutputDir, [string]$TrainTypes)
    $args = @(
        "scripts\train_m3net_conflict_aug.py",
        "--output-dir", $OutputDir,
        "--epochs", "$Epochs",
        "--batch-size", "16",
        "--num-workers", "0",
        "--seed", "2026",
        "--conflict-types", $TrainTypes,
        "--conflict-prob", "1.0",
        "--conflict-severity", "0.5",
        "--conflict-loss-weight", "1.5"
    )
    if ($NoCuda) {
        $args += "--no-cuda"
    }
    return $args
}

function M3NetEvalArgs {
    param([string]$Checkpoint, [string]$OutputDir, [string]$HeldOut)
    $args = @(
        "eval_conflict_protocol.py",
        "--model-kind", "m3net",
        "--code-root", ".",
        "--checkpoint", $Checkpoint,
        "--output-dir", $OutputDir,
        "--protocols", "clean,seen,unseen,$HeldOut",
        "--batch-size", "16",
        "--strict-load",
        "--seen-conflicts", (Join-Types $SeenTypes),
        "--unseen-conflicts", "emotion_opposite_swap,context,multi",
        "--conflict-severity", "0.5"
    )
    if ($NoCuda) {
        $args += "--no-cuda"
    }
    return $args
}

function CMERCTrainArgs {
    param([string]$OutputDir, [string]$TrainTypes)
    $args = @(
        "scripts\train_m3net_conflict_aug.py",
        "--model-kind", "cmerc",
        "--code-root", "CMERC",
        "--checkpoint-prefix", "cmerc",
        "--output-dir", $OutputDir,
        "--epochs", "$Epochs",
        "--batch-size", "16",
        "--num-workers", "0",
        "--seed", "2026",
        "--conflict-types", $TrainTypes,
        "--conflict-prob", "1.0",
        "--conflict-severity", "0.5",
        "--conflict-loss-weight", "1.5"
    )
    if ($NoCuda) {
        $args += "--no-cuda"
    }
    return $args
}

function CMERCEvalArgs {
    param([string]$Checkpoint, [string]$OutputDir)
    $args = @(
        "eval_conflict_protocol.py",
        "--model-kind", "cmerc",
        "--code-root", "CMERC",
        "--checkpoint", $Checkpoint,
        "--output-dir", $OutputDir,
        "--protocols", "clean,seen,unseen",
        "--batch-size", "16",
        "--strict-load",
        "--seen-conflicts", (Join-Types $SeenTypes),
        "--unseen-conflicts", "emotion_opposite_swap,context,multi",
        "--conflict-severity", "0.5"
    )
    if ($NoCuda) {
        $args += "--no-cuda"
    }
    return $args
}

Write-Stage "Workspace: $Root"
Write-Stage "Logs: $LogRoot"

Invoke-PythonStep "00_compile" @(
    "-m", "py_compile",
    "train_cast.py",
    "test_cast.py",
    "eval_conflict_protocol.py",
    "scripts\train_m3net_conflict_aug.py",
    "scripts\build_supplemental_experiment_artifacts.py",
    "scripts\build_mc_dropout_conformal_artifacts.py",
    "scripts\build_raw_level_sanity_artifacts.py"
)

foreach ($heldOut in $SeenTypes) {
    $trainTypes = @($SeenTypes | Where-Object { $_ -ne $heldOut })
    $trainCsv = Join-Types $trainTypes
    $safeHeldOut = ($heldOut -replace "[^\w\.-]+", "_")

    $castOut = "runs\supplemental_cast_loo_$safeHeldOut"
    Invoke-PythonStep "CAST leave-one-out holdout $heldOut" `
        (CastBaseArgs $castOut $trainCsv $heldOut) `
        "$castOut\test_seen_conflict_report.json"

    $m3TrainOut = "runs\supplemental_m3net_loo_train_$safeHeldOut"
    Invoke-PythonStep "M3Net conflict-aug leave-one train $heldOut" `
        (M3NetTrainArgs $m3TrainOut $trainCsv) `
        "$m3TrainOut\best_m3net.pt"

    $m3EvalOut = "runs\supplemental_eval_m3net_loo_$safeHeldOut"
    Invoke-PythonStep "M3Net conflict-aug leave-one eval $heldOut" `
        (M3NetEvalArgs "$m3TrainOut\best_m3net.pt" $m3EvalOut $heldOut) `
        "$m3EvalOut\$($heldOut)_conflict_report.json"
}

$mediaTrainCsv = Join-Types $MultimediaTypes
Invoke-PythonStep "CAST cross-protocol media-train seen-test" `
    (CastBaseArgs "runs\supplemental_cast_train_media_failures" $mediaTrainCsv (Join-Types $SeenTypes)) `
    "runs\supplemental_cast_train_media_failures\test_seen_conflict_report.json"

$allSeenCsv = Join-Types $SeenTypes
Invoke-PythonStep "CMERC conflict-aug train" `
    (CMERCTrainArgs "runs\supplemental_cmerc_conflict_aug_seed2026" $allSeenCsv) `
    "runs\supplemental_cmerc_conflict_aug_seed2026\best_cmerc.pt"

Invoke-PythonStep "CMERC conflict-aug eval" `
    (CMERCEvalArgs "runs\supplemental_cmerc_conflict_aug_seed2026\best_cmerc.pt" "runs\supplemental_eval_cmerc_conflict_aug_seed2026") `
    "runs\supplemental_eval_cmerc_conflict_aug_seed2026\summary.json"

Invoke-PythonStep "Build supplemental posthoc artifacts" @(
    "scripts\build_supplemental_experiment_artifacts.py"
)

Invoke-PythonStep "Build MC-dropout and conformal artifacts" @(
    "scripts\build_mc_dropout_conformal_artifacts.py",
    "--mc-passes", "10",
    "--batch-size", "16",
    "--seed", "67137"
)

Invoke-PythonStep "Build raw-level sanity artifacts" @(
    "scripts\build_raw_level_sanity_artifacts.py",
    "--sample-size", "80",
    "--split", "test",
    "--seed", "2026"
)

Write-Stage "ALL DONE"
Write-Host ""
Write-Host "Supplemental artifacts: $Root\experiments\supplemental"
Write-Host "Logs: $LogRoot"
