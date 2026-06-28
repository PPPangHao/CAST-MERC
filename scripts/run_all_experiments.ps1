<#
.SYNOPSIS
  One-command reproduction for the CAST-MERC/M3Net/CMERC MELD experiments.

.USAGE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_all_experiments.ps1

.NOTES
  Default runtime is long because CMERC is intentionally trained twice:
  one run for the CMERC-BestF1 row and one rerun that also provides Last.
#>

[CmdletBinding()]
param(
    [string]$PythonExe = "D:\Users\58426\miniconda3\envs\py312\python.exe",
    [string]$Root = "",
    [string]$MeldRaw = "D:\LNNU\idea2\Dataset\MELD.Raw",
    [switch]$SkipCmercDuplicate,
    [switch]$SkipCirTrainingVariants,
    [switch]$SkipGammaFullSweep
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$CmercRoot = Join-Path $Root "CMERC"
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $Root "experiments\run_all_logs\$RunStamp"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

$ErrorSummary = New-Object System.Collections.Generic.List[string]

function Write-Stage {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -LiteralPath (Join-Path $LogRoot "run_all.log") -Value $line -Encoding UTF8
}

function Convert-StepName {
    param([string]$Name)
    return ($Name -replace "[^\w\.-]+", "_")
}

function Assert-RequiredPaths {
    param([string[]]$Paths)
    foreach ($path in $Paths) {
        $resolved = if ([System.IO.Path]::IsPathRooted($path)) { $path } else { Join-Path $Root $path }
        if (-not (Test-Path -LiteralPath $resolved)) {
            throw "Required output is missing: $resolved"
        }
    }
}

function Assert-PathUpdatedAfter {
    param([string]$Path, [datetime]$After)
    $resolved = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path $Root $Path }
    if (-not (Test-Path -LiteralPath $resolved)) {
        throw "Required output is missing: $resolved"
    }
    $item = Get-Item -LiteralPath $resolved
    if ($item.LastWriteTime -lt $After) {
        throw "Required output was not refreshed in this run: $resolved"
    }
}

function Assert-JsonNumberAtLeast {
    param([string]$Path, [string]$PropertyPath, [double]$Minimum)
    $resolved = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path $Root $Path }
    if (-not (Test-Path -LiteralPath $resolved)) {
        throw "Required JSON is missing: $resolved"
    }
    $data = Get-Content -LiteralPath $resolved -Raw -Encoding UTF8 | ConvertFrom-Json
    $value = $data
    foreach ($part in $PropertyPath.Split(".")) {
        $value = $value.$part
    }
    if ([double]$value -lt $Minimum) {
        throw "$resolved has $PropertyPath=$value, expected >= $Minimum"
    }
}

function Assert-JsonNumberEquals {
    param([string]$Path, [string]$PropertyPath, [double]$Expected, [double]$Tolerance = 1e-9)
    $resolved = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path $Root $Path }
    if (-not (Test-Path -LiteralPath $resolved)) {
        throw "Required JSON is missing: $resolved"
    }
    $data = Get-Content -LiteralPath $resolved -Raw -Encoding UTF8 | ConvertFrom-Json
    $value = $data
    foreach ($part in $PropertyPath.Split(".")) {
        $value = $value.$part
    }
    if ([Math]::Abs([double]$value - $Expected) -gt $Tolerance) {
        throw "$resolved has $PropertyPath=$value, expected $Expected"
    }
}

function ConvertTo-ProcessArgument {
    param([AllowNull()][string]$Argument)

    if ($null -eq $Argument) {
        return '""'
    }

    # PowerShell 5.1 / .NET Framework does not have ProcessStartInfo.ArgumentList.
    # Build a safe command-line string for ProcessStartInfo.Arguments instead.
    if ($Argument -notmatch '[\s"]') {
        return $Argument
    }

    return '"' + ($Argument -replace '"', '\"') + '"'
}

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string]$WorkDir,
        [string[]]$Arguments,
        [string[]]$RequiredPaths = @(),
        [switch]$AllowNonZero
    )

    $safeName = Convert-StepName $Name
    $stdout = Join-Path $LogRoot "$safeName.stdout.log"
    $stderr = Join-Path $LogRoot "$safeName.stderr.log"
    $argvPath = Join-Path $LogRoot "$safeName.argv.txt"

    Write-Stage "START $Name"
    Set-Content -LiteralPath $argvPath -Value (($PythonExe, $Arguments) -join " ") -Encoding UTF8

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $PythonExe
    $psi.WorkingDirectory = $WorkDir
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.Arguments = (($Arguments | ForEach-Object { ConvertTo-ProcessArgument $_ }) -join " ")

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi

    [void]$proc.Start()

    # Read both streams asynchronously so a long stdout/stderr log cannot deadlock.
    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()

    $proc.WaitForExit()
    $exitCode = $proc.ExitCode

    $outText = $stdoutTask.Result
    $errText = $stderrTask.Result

    Set-Content -LiteralPath $stdout -Value $outText -Encoding UTF8
    Set-Content -LiteralPath $stderr -Value $errText -Encoding UTF8

    if ($exitCode -ne 0) {
        $message = "$Name exited with code $exitCode. stdout=$stdout stderr=$stderr"
        if ($AllowNonZero) {
            Write-Stage "WARN $message"
        }
        else {
            throw $message
        }
    }

    if ($RequiredPaths.Count -gt 0) {
        Assert-RequiredPaths $RequiredPaths
    }
    Write-Stage "DONE  $Name"
}
function Invoke-CheckedStep {
    param(
        [string]$Name,
        [scriptblock]$Body
    )
    try {
        & $Body
    }
    catch {
        $msg = "$Name failed: $($_.Exception.Message)"
        $ErrorSummary.Add($msg)
        Write-Stage "FAIL  $msg"
        throw
    }
}

function BaseCastArgs {
    param([string]$OutputDir, [int]$Seed, [string]$ConflictTypes)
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
        "--conflict_types", $ConflictTypes,
        "--seen_eval_conflicts", "text_swap,audio_swap,visual_swap,dropout,noise",
        "--unseen_eval_conflicts", "emotion_opposite_swap,context,multi",
        "--output_dir", $OutputDir,
        "--num_workers", "0",
        "--seed", "$Seed"
    )
}

function CmercTrainArgs {
    param([string]$OutputDir)
    return @(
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
        "--seed", "67137",
        "--calibrate",
        "--rank_coff", "0.002",
        "--contrastlearning",
        "--mscl_coff", "0.15",
        "--cscl_coff", "0.15",
        "--courselearning",
        "--epoch_ratio", "0.4",
        "--scheduler_steps", "1",
        "--num-workers", "0",
        "--output-dir", $OutputDir
    )
}

Write-Stage "Workspace: $Root"
Write-Stage "Logs: $LogRoot"

Assert-RequiredPaths @(
    $PythonExe,
    "MELD_features\MELD_features_raw1.pkl",
    "MELD_features\meld_features_roberta.pkl",
    "train.py",
    "train_cast.py",
    "test_cast.py",
    "eval_conflict_protocol.py",
    "select_cir_gamma.py",
    "summarize_conflict_results.py",
    "CMERC\train_cm.py"
)

if (-not (Test-Path -LiteralPath $MeldRaw)) {
    throw "MELD raw dataset path does not exist: $MeldRaw"
}

Invoke-CheckedStep "compile" {
    Invoke-PythonStep `
        -Name "00_compile" `
        -WorkDir $Root `
        -Arguments @(
            "-m", "py_compile",
            "train.py",
            "train_cast.py",
            "test_cast.py",
            "eval_conflict_protocol.py",
            "select_cir_gamma.py",
            "summarize_conflict_results.py",
            "cast_metrics.py",
            "CMERC\train_cm.py"
        )
}

Invoke-CheckedStep "Original M3Net train" {
    $stepStart = Get-Date
    Invoke-PythonStep `
        -Name "01_m3net_train" `
        -WorkDir $Root `
        -AllowNonZero `
        -RequiredPaths @(
            "runs\m3net_meld_seed67137_repro\best_m3net.pt",
            "runs\m3net_meld_seed67137_repro\last_epoch_report.json"
        ) `
        -Arguments @(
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
            "--output-dir", "runs\m3net_meld_seed67137_repro"
        )
    Assert-PathUpdatedAfter "runs\m3net_meld_seed67137_repro\last_epoch_report.json" $stepStart
    Assert-JsonNumberAtLeast "runs\m3net_meld_seed67137_repro\last_epoch_report.json" "epoch" 15
}

Invoke-CheckedStep "Original M3Net eval" {
    Invoke-PythonStep `
        -Name "02_m3net_eval" `
        -WorkDir $Root `
        -RequiredPaths @("runs\eval_m3net_original_best\summary.json") `
        -Arguments @(
            "eval_conflict_protocol.py",
            "--model-kind", "m3net",
            "--code-root", ".",
            "--checkpoint", "runs\m3net_meld_seed67137_repro\best_m3net.pt",
            "--output-dir", "runs\eval_m3net_original_best",
            "--protocols", "clean,seen,unseen,stress",
            "--batch-size", "16",
            "--strict-load"
        )
}

Invoke-CheckedStep "M3Net TS eval" {
    Invoke-PythonStep `
        -Name "03_m3net_ts_eval" `
        -WorkDir $Root `
        -RequiredPaths @("runs\eval_m3net_original_best_ts\summary.json") `
        -Arguments @(
            "eval_conflict_protocol.py",
            "--model-kind", "m3net",
            "--code-root", ".",
            "--checkpoint", "runs\m3net_meld_seed67137_repro\best_m3net.pt",
            "--output-dir", "runs\eval_m3net_original_best_ts",
            "--protocols", "clean,seen,unseen,stress",
            "--batch-size", "16",
            "--fit-temperature",
            "--temperature-split", "dev",
            "--strict-load"
        )
}

Invoke-CheckedStep "CMERC train original" {
    $stepStart = Get-Date
    Invoke-PythonStep `
        -Name "04_cmerc_train_original" `
        -WorkDir $CmercRoot `
        -AllowNonZero `
        -RequiredPaths @(
            "CMERC\runs\cmerc_meld_official_seed67137\best_cmerc.pt",
            "CMERC\runs\cmerc_meld_official_seed67137\last_epoch_report.json"
        ) `
        -Arguments (CmercTrainArgs "runs\cmerc_meld_official_seed67137")
    Assert-PathUpdatedAfter "CMERC\runs\cmerc_meld_official_seed67137\last_epoch_report.json" $stepStart
    Assert-JsonNumberAtLeast "CMERC\runs\cmerc_meld_official_seed67137\last_epoch_report.json" "epoch" 40
}

Invoke-CheckedStep "CMERC BestF1 original eval" {
    Invoke-PythonStep `
        -Name "05_cmerc_best_original_eval" `
        -WorkDir $Root `
        -RequiredPaths @("runs\eval_cmerc_bestf1_seed67137_original\summary.json") `
        -Arguments @(
            "eval_conflict_protocol.py",
            "--model-kind", "cmerc",
            "--code-root", "CMERC",
            "--checkpoint", "CMERC\runs\cmerc_meld_official_seed67137\best_cmerc.pt",
            "--output-dir", "runs\eval_cmerc_bestf1_seed67137_original",
            "--protocols", "clean,seen,unseen,stress",
            "--batch-size", "16",
            "--strict-load"
        )
}

if (-not $SkipCmercDuplicate) {
    Invoke-CheckedStep "CMERC train rerun" {
        $stepStart = Get-Date
        Invoke-PythonStep `
            -Name "06_cmerc_train_rerun" `
            -WorkDir $CmercRoot `
            -AllowNonZero `
            -RequiredPaths @(
                "CMERC\runs\cmerc_meld_official_seed67137_rerun\best_cmerc.pt",
                "CMERC\runs\cmerc_meld_official_seed67137_rerun\last_cmerc.pt"
            ) `
            -Arguments (CmercTrainArgs "runs\cmerc_meld_official_seed67137_rerun")
        Assert-PathUpdatedAfter "CMERC\runs\cmerc_meld_official_seed67137_rerun\last_epoch_report.json" $stepStart
        Assert-JsonNumberAtLeast "CMERC\runs\cmerc_meld_official_seed67137_rerun\last_epoch_report.json" "epoch" 40
    }

    Invoke-CheckedStep "CMERC rerun BestF1 eval" {
        Invoke-PythonStep `
            -Name "07_cmerc_best_rerun_eval" `
            -WorkDir $Root `
            -RequiredPaths @("runs\eval_cmerc_bestf1_seed67137_rerun\summary.json") `
            -Arguments @(
                "eval_conflict_protocol.py",
                "--model-kind", "cmerc",
                "--code-root", "CMERC",
                "--checkpoint", "CMERC\runs\cmerc_meld_official_seed67137_rerun\best_cmerc.pt",
                "--output-dir", "runs\eval_cmerc_bestf1_seed67137_rerun",
                "--protocols", "clean,seen,unseen,stress",
                "--batch-size", "16",
                "--strict-load"
            )
    }

    Invoke-CheckedStep "CMERC Last eval" {
        Invoke-PythonStep `
            -Name "08_cmerc_last_eval" `
            -WorkDir $Root `
            -RequiredPaths @("runs\eval_cmerc_last_seed67137_rerun\summary.json") `
            -Arguments @(
                "eval_conflict_protocol.py",
                "--model-kind", "cmerc",
                "--code-root", "CMERC",
                "--checkpoint", "CMERC\runs\cmerc_meld_official_seed67137_rerun\last_cmerc.pt",
                "--output-dir", "runs\eval_cmerc_last_seed67137_rerun",
                "--protocols", "clean,seen,unseen,stress",
                "--batch-size", "16",
                "--strict-load"
            )
    }
}

Invoke-CheckedStep "CAST strict train/eval" {
    Invoke-PythonStep `
        -Name "09_cast_strict" `
        -WorkDir $Root `
        -RequiredPaths @(
            "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt",
            "runs\cast_m3net_robust_eta5_seed2026\test_clean_report.json",
            "runs\cast_m3net_robust_eta5_seed2026\test_seen_conflict_report.json",
            "runs\cast_m3net_robust_eta5_seed2026\test_unseen_conflict_report.json"
        ) `
        -Arguments (BaseCastArgs "runs\cast_m3net_robust_eta5_seed2026" 2026 "text_swap,audio_swap,visual_swap,dropout,noise")
}

Invoke-CheckedStep "CAST full-stress train/eval" {
    Invoke-PythonStep `
        -Name "10_cast_fullstress" `
        -WorkDir $Root `
        -RequiredPaths @(
            "runs\cast_m3net_fullstress_eta5\best_cast.pt",
            "runs\cast_m3net_fullstress_eta5\test_clean_report.json",
            "runs\cast_m3net_fullstress_eta5\test_seen_conflict_report.json",
            "runs\cast_m3net_fullstress_eta5\test_unseen_conflict_report.json"
        ) `
        -Arguments (BaseCastArgs "runs\cast_m3net_fullstress_eta5" 67137 "text_swap,audio_swap,visual_swap,dropout,noise,emotion_opposite_swap,high_confidence_swap,context,multi")
}

if (-not $SkipCirTrainingVariants) {
    Invoke-CheckedStep "CAST CIR loss lambda 0.5" {
        $args = BaseCastArgs "runs\cast_m3net_cir_l05_seed2026" 2026 "text_swap,audio_swap,visual_swap,dropout,noise"
        $args += @("--lambda_cir", "0.5", "--cir_margin", "0.0")
        Invoke-PythonStep `
            -Name "11_cast_cir_l05" `
            -WorkDir $Root `
            -RequiredPaths @("runs\cast_m3net_cir_l05_seed2026\test_seen_conflict_report.json") `
            -Arguments $args
    }

    Invoke-CheckedStep "CAST CIR loss robust selection" {
        $args = BaseCastArgs "runs\cast_m3net_cir_l03_cal02_robust_seed2026" 2026 "text_swap,audio_swap,visual_swap,dropout,noise"
        $args += @(
            "--lambda_cir", "0.3",
            "--lambda_cal", "0.2",
            "--cir_margin", "0.0",
            "--selection_metric", "robust",
            "--selection_conflict_weight", "0.3",
            "--selection_source_weight", "0.05",
            "--selection_ece_weight", "0.4",
            "--selection_cir_weight", "0.3"
        )
        Invoke-PythonStep `
            -Name "12_cast_cir_l03_cal02_robust" `
            -WorkDir $Root `
            -RequiredPaths @("runs\cast_m3net_cir_l03_cal02_robust_seed2026\test_seen_conflict_report.json") `
            -Arguments $args
    }
}

$Gammas = if ($SkipGammaFullSweep) { @("0.3") } else { @("0.2", "0.3", "0.4", "0.5", "1.0", "2.0", "3.0", "5.0") }
foreach ($gamma in $Gammas) {
    Invoke-CheckedStep "CAST CIR-damp gamma $gamma" {
        Invoke-PythonStep `
            -Name ("13_cast_gamma_" + $gamma) `
            -WorkDir $Root `
            -RequiredPaths @("runs\cast_m3net_robust_eta5_seed2026_gamma$gamma\test_seen_conflict_report.json") `
            -Arguments @(
                "test_cast.py",
                "--checkpoint", "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt",
                "--output_dir", "runs\cast_m3net_robust_eta5_seed2026_gamma$gamma",
                "--num_workers", "0",
                "--conflict_temp_gamma", "$gamma"
            )
    }
}

Invoke-CheckedStep "CIR gamma dev selection" {
    Invoke-PythonStep `
        -Name "14_select_cir_gamma" `
        -WorkDir $Root `
        -RequiredPaths @(
            "experiments\cir_gamma_selection\selected_gamma_report.json",
            "experiments\cir_gamma_selection\gamma_sensitivity.md"
        ) `
        -Arguments @(
            "select_cir_gamma.py",
            "--checkpoint", "runs\cast_m3net_robust_eta5_seed2026\best_cast.pt",
            "--output_dir", "experiments\cir_gamma_selection",
            "--gammas", "0.0,0.1,0.2,0.3,0.4,0.5,0.8,1.0,2.0,3.0,5.0",
            "--clean_ece_tolerance_percent", "1.5",
            "--batch_size", "16",
            "--num_workers", "0",
            "--require_m3net_features"
        )
    Assert-JsonNumberEquals "experiments\cir_gamma_selection\selected_gamma_report.json" "selection.selected_gamma" 0.3
}

Invoke-CheckedStep "final summaries" {
    Invoke-PythonStep `
        -Name "99_summarize" `
        -WorkDir $Root `
        -RequiredPaths @(
            "experiments\final_conflict_comparison.md",
            "experiments\final_conflict_comparison.json",
            "experiments\cir_gamma_sweep.md",
            "experiments\cir_training_variants.md",
            "experiments\cir_gamma_selection\gamma_sensitivity.md",
            "experiments\cir_gamma_selection\selected_gamma_report.json"
        ) `
        -Arguments @("summarize_conflict_results.py")
}

Write-Stage "ALL DONE"
Write-Host ""
Write-Host "Final table: $Root\experiments\final_conflict_comparison.md"
Write-Host "CIR gamma sweep: $Root\experiments\cir_gamma_sweep.md"
Write-Host "CIR gamma dev selection: $Root\experiments\cir_gamma_selection\selected_gamma_report.json"
Write-Host "CIR training variants: $Root\experiments\cir_training_variants.md"
Write-Host "Logs: $LogRoot"
