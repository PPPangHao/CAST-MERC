<#
.SYNOPSIS
  Run same-backbone CAST-MERC attribution controls.

.USAGE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_same_backbone_controls.ps1

.NOTES
  Each row uses train_cast.py with the same M3Net features, compact CAST encoder,
  AdamW optimizer, seed, clean-dev checkpoint rule, and final test protocol.
  Completed runs are skipped when their final seen-conflict report exists.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [string]$MeldRaw = "D:\LNNU\idea2\Dataset\MELD.Raw",
    [switch]$NoCuda
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\same_backbone_logs\$RunStamp"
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
        throw "$Name failed with exit code $exitCode. log=$combined"
    }
    Write-Stage "DONE  $Name"
}

function BaseCastArgs {
    param([string]$OutputDir)
    $args = @(
        "train_cast.py",
        "--dataset_root", $MeldRaw,
        "--feature_mode", "m3net",
        "--require_m3net_features",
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
        "--conflict_types", "text_swap,audio_swap,visual_swap,dropout,noise",
        "--seen_eval_conflicts", "text_swap,audio_swap,visual_swap,dropout,noise",
        "--unseen_eval_conflicts", "emotion_opposite_swap,context,multi",
        "--conflict_prob", "1.0",
        "--conflict_severity", "0.5",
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

function Invoke-ControlRun {
    param(
        [string]$Name,
        [string]$OutputDir,
        [string[]]$ExtraArgs
    )
    $report = Join-Path $Root (Join-Path $OutputDir "test_seen_conflict_report.json")
    if (Test-Path -LiteralPath $report) {
        Write-Stage "SKIP  $Name existing output: $report"
        return
    }
    Invoke-PythonStep $Name ((BaseCastArgs $OutputDir) + $ExtraArgs)
}

Write-Stage "Workspace: $Root"
Write-Stage "Logs: $LogRoot"

Invoke-PythonStep "00_compile" @(
    "-m", "py_compile",
    "model_cast.py",
    "train_cast.py",
    "test_cast.py",
    "scripts\build_same_backbone_artifacts.py",
    "scripts\build_posthoc_calibration_artifacts.py"
)

$controls = @(
    @{
        Name = "01_backbone_only"
        Output = "runs\cast_same_backbone_backbone_only"
        Args = @(
            "--stage", "clean",
            "--conflict_prob", "0.0",
            "--beta", "0.0",
            "--lambda_conf", "0.0",
            "--lambda_src", "0.0",
            "--lambda_risk", "0.0",
            "--lambda_mono", "0.0",
            "--lambda_cal", "0.0",
            "--clean_conflict_weight", "0.0",
            "--clean_source_weight", "0.0",
            "--no_router",
            "--no_ccts",
            "--no_source_head",
            "--no_risk_head"
        )
    },
    @{
        Name = "02_conflict_aug"
        Output = "runs\cast_same_backbone_conflict_aug"
        Args = @(
            "--stage", "cast",
            "--lambda_conf", "0.0",
            "--lambda_src", "0.0",
            "--lambda_risk", "0.0",
            "--lambda_mono", "0.0",
            "--lambda_cal", "0.0",
            "--clean_conflict_weight", "0.0",
            "--clean_source_weight", "0.0",
            "--no_router",
            "--no_ccts",
            "--no_source_head",
            "--no_risk_head"
        )
    },
    @{
        Name = "03_conflict_evidence"
        Output = "runs\cast_same_backbone_conflict_evidence"
        Args = @(
            "--stage", "cast",
            "--lambda_src", "0.0",
            "--lambda_risk", "0.0",
            "--lambda_mono", "0.0",
            "--lambda_cal", "0.0",
            "--clean_source_weight", "0.0",
            "--no_router",
            "--no_ccts",
            "--no_source_head",
            "--no_risk_head"
        )
    },
    @{
        Name = "04_source_head"
        Output = "runs\cast_same_backbone_source_head"
        Args = @(
            "--stage", "cast",
            "--lambda_risk", "0.0",
            "--lambda_mono", "0.0",
            "--lambda_cal", "0.0",
            "--no_router",
            "--no_ccts",
            "--no_risk_head"
        )
    },
    @{
        Name = "05_router"
        Output = "runs\cast_same_backbone_router"
        Args = @(
            "--stage", "cast",
            "--lambda_risk", "0.0",
            "--lambda_mono", "0.0",
            "--lambda_cal", "0.0",
            "--no_ccts",
            "--no_risk_head"
        )
    },
    @{
        Name = "06_calibration"
        Output = "runs\cast_same_backbone_calibration"
        Args = @(
            "--stage", "cast",
            "--lambda_risk", "0.0",
            "--lambda_mono", "0.0",
            "--no_risk_head"
        )
    },
    @{
        Name = "07_risk_head"
        Output = "runs\cast_same_backbone_risk_head"
        Args = @(
            "--stage", "cast",
            "--lambda_mono", "0.0"
        )
    }
)

foreach ($control in $controls) {
    Invoke-ControlRun $control.Name $control.Output $control.Args
}

Invoke-PythonStep "08_build_same_backbone_artifacts" @(
    "scripts\build_same_backbone_artifacts.py"
)
Invoke-PythonStep "09_build_posthoc_calibration_artifacts" @(
    "scripts\build_posthoc_calibration_artifacts.py"
)

Write-Stage "ALL DONE"
Write-Host ""
Write-Host "Same-backbone artifacts: $Root\experiments\same_backbone"
Write-Host "Post-hoc calibration artifacts: $Root\experiments\posthoc_calibration"
Write-Host "Logs: $LogRoot"
