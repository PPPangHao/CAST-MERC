param(
    [string]$Python = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Suite = "audio_snr_20db,audio_snr_10db,audio_truncation,visual_face_occlusion,visual_face_missing,visual_track_failure,text_asr_dropout,text_asr_substitution,transcript_mismatch,av_temporal_shift,speaker_context_mismatch",
    [int]$Seed = 67137,
    [int]$BatchSize = 16,
    [switch]$NoCuda
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Invoke-CheckedPython {
    param(
        [string]$Name,
        [string[]]$Arguments,
        [string]$RequiredPath = ""
    )
    if ($RequiredPath -and (Test-Path $RequiredPath)) {
        Write-Host "[$Name] skip existing output: $RequiredPath"
        return
    }
    Write-Host "[$Name] $Python $($Arguments -join ' ')"
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

$commonEval = @(
    "--feature-pickle", "MELD_features\MELD_features_raw1.pkl",
    "--roberta-pickle", "MELD_features\meld_features_roberta.pkl",
    "--protocols", "clean,multimedia",
    "--multimedia-conflicts", $Suite,
    "--conflict-prob", "1.0",
    "--conflict-severity", "0.5",
    "--batch-size", "$BatchSize",
    "--num-workers", "0",
    "--seed", "$Seed",
    "--strict-load"
)
if ($NoCuda) {
    $commonEval += "--no-cuda"
}

$m3netArgs = @(
    "eval_conflict_protocol.py",
    "--model-kind", "m3net",
    "--checkpoint", "runs\m3net_meld_seed67137_repro\best_m3net.pt",
    "--code-root", ".",
    "--output-dir", "runs\eval_m3net_multimedia_failures"
) + $commonEval
Invoke-CheckedPython "M3Net multimedia failures" $m3netArgs "runs\eval_m3net_multimedia_failures\multimedia_conflict_rows.jsonl"

$cmercArgs = @(
    "eval_conflict_protocol.py",
    "--model-kind", "cmerc",
    "--checkpoint", "CMERC\runs\cmerc_meld_official_seed67137\best_cmerc.pt",
    "--code-root", "CMERC",
    "--output-dir", "runs\eval_cmerc_multimedia_failures"
) + $commonEval
Invoke-CheckedPython "CMERC multimedia failures" $cmercArgs "runs\eval_cmerc_multimedia_failures\multimedia_conflict_rows.jsonl"

$castArgs = @(
    "train_cast.py",
    "--eval_only",
    "--checkpoint", "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt",
    "--output_dir", "runs\cast_multimedia_failures_gamma0.3",
    "--feature_mode", "m3net",
    "--require_m3net_features",
    "--seen_eval_conflicts", $Suite,
    "--unseen_eval_conflicts", "none",
    "--conflict_severity", "0.5",
    "--conflict_temp_gamma", "0.3",
    "--batch_size", "$BatchSize",
    "--num_workers", "0",
    "--seed", "$Seed"
)
if ($NoCuda) {
    $castArgs += "--no_cuda"
}
Invoke-CheckedPython "CAST multimedia failures" $castArgs "runs\cast_multimedia_failures_gamma0.3\test_seen_conflict.jsonl"

Invoke-CheckedPython "Build multimedia failure artifacts" @(
    "scripts\build_multimedia_failure_artifacts.py"
)

Write-Host "Multimedia failure suite complete: $Root\experiments\multimedia_failures"
