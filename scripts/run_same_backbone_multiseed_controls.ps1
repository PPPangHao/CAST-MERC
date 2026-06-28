<#
.SYNOPSIS
  Run three-seed same-backbone CAST-MERC attribution controls.

.DESCRIPTION
  Reuses the completed seed 2026 same-backbone ladder when present, and runs the
  same ladder for additional seeds. Final full CAST-MERC rows are read from the
  existing main multi-seed runs by the artifact builder.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [string]$MeldRaw = "D:\LNNU\idea2\Dataset\MELD.Raw",
    [int[]]$Seeds = @(67137, 1475, 2026),
    [switch]$NoCuda
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\same_backbone_logs\multiseed_$RunStamp"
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

function SeededOutput {
    param([string]$BaseName, [int]$Seed)
    if ($Seed -eq 2026) {
        return "runs\cast_same_backbone_$BaseName"
    }
    return "runs\cast_same_backbone_$($BaseName)_seed$Seed"
}

function BaseCastArgs {
    param([string]$OutputDir, [int]$Seed)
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
        "--seed", "$Seed"
    )
    if ($NoCuda) {
        $args += "--no_cuda"
    }
    return $args
}

$controls = @(
    @{
        Name = "01_backbone_only"
        Base = "backbone_only"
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
        Base = "conflict_aug"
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
        Base = "conflict_evidence"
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
        Base = "source_head"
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
        Base = "router"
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
        Base = "calibration"
        Args = @(
            "--stage", "cast",
            "--lambda_risk", "0.0",
            "--lambda_mono", "0.0",
            "--no_risk_head"
        )
    },
    @{
        Name = "07_risk_head"
        Base = "risk_head"
        Args = @(
            "--stage", "cast",
            "--lambda_mono", "0.0"
        )
    }
)

Write-Stage "Workspace: $Root"
Write-Stage "Logs: $LogRoot"
Write-Stage "Seeds: $($Seeds -join ',')"

Invoke-PythonStep "00_compile" @(
    "-m", "py_compile",
    "model_cast.py",
    "train_cast.py",
    "test_cast.py",
    "scripts\build_same_backbone_multiseed_artifacts.py"
)

foreach ($seed in $Seeds) {
    foreach ($control in $controls) {
        $output = SeededOutput $control.Base $seed
        Invoke-PythonStep "$($control.Name) seed $seed" `
            ((BaseCastArgs $output $seed) + $control.Args) `
            "$output\test_seen_conflict_report.json"
    }
}

Invoke-PythonStep "08_build_same_backbone_multiseed_artifacts" @(
    "scripts\build_same_backbone_multiseed_artifacts.py",
    "--seeds",
    ($Seeds -join ",")
)

Write-Stage "ALL DONE"
Write-Host ""
Write-Host "Same-backbone multi-seed artifacts: $Root\experiments\same_backbone"
Write-Host "Logs: $LogRoot"
