<#
.SYNOPSIS
  One-command reproduction pipeline: archives\ (read-only source archives) -> results\ (CPU only, Windows PowerShell 5.1).

.DESCRIPTION
  Runs, in order: [optional venv setup], archive verification, copy+extract, BIG IDEAs 1-min Parquet summaries,
  Phase 0 EDA, Phase 2 preprocessing (windows + folds), Phase 3 baselines, Phase 4 hybrid model + ablations,
  NFP personalisation comparator, discretisation check, H4, Phase 5 evaluation, sensitivity analyses, figures.
  The hybrid/baseline steps mirror experiments\queue_phase3_4.ps1 (same scripts, same arguments).
  Every step logs to experiments\logs\reproduce_<step>.log; a step that exits non-zero stops the pipeline.
  Resume with -From <step>. Seeds are fixed inside the scripts (see REPRODUCE.md); no seed is taken from the command line.

.PARAMETER Setup    Create .venv (python -m venv) and pip install -r requirements.txt (needs internet, ~GBs for torch CPU wheel).
.PARAMETER From     First step to run (earlier steps are skipped). Use -List to see step names.
.PARAMETER To       Last step to run (default: last).
.PARAMETER Threads  Sets $env:BIOMED_THREADS if not already set (default 2; src\exp.py:set_threads reads it).
.PARAMETER Cores    Pin the pipeline to this many logical cores at BelowNormal priority (default 2, i.e. ~50 % of a 4-core CPU; 0 = no cap).
.PARAMETER Crc      Also run the slow full-CRC archive test in the verify step.
.PARAMETER List     Print step names and exit.
.PARAMETER DryRun   Print the commands that would run and exit.

.EXAMPLE
  .\reproduce.ps1 -Setup
  .\reproduce.ps1 -From prep_phase2
#>
[CmdletBinding()]
param(
    [switch]$Setup,
    [string]$From = 'verify_archives',
    [string]$To = 'figures',
    [int]$Threads = 2,
    [int]$Cores = 2,
    [switch]$Crc,
    [switch]$List,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$logDir = Join-Path $PSScriptRoot 'experiments\logs'
$env:PYTHONWARNINGS = 'ignore'
$env:PYTHONUTF8 = '1'
if (-not $env:BIOMED_THREADS) { $env:BIOMED_THREADS = "$Threads" }
# CPU cap: pin this shell (and so every child python, which inherits it) to the first $Cores logical cores, low priority.
if ($Cores -gt 0 -and -not $DryRun) {
    $me = Get-Process -Id $PID
    $me.ProcessorAffinity = [IntPtr]([int]([math]::Pow(2, [math]::Min($Cores, [Environment]::ProcessorCount)) - 1))
    $me.PriorityClass = 'BelowNormal'
}

# ---- step table (name, script, args) ---------------------------------------------------------------
$steps = New-Object System.Collections.ArrayList
function Add-Step([string]$Name, [string]$Script, [string[]]$StepArgs = @(), [bool]$Optional = $false) {
    [void]$steps.Add([pscustomobject]@{ Name = $Name; Script = $Script; Args = $StepArgs; Optional = $Optional })
}

$verifyArgs = @(); if ($Crc) { $verifyArgs = @('--crc') }
Add-Step 'verify_archives' 'src\verify_archives.py' $verifyArgs          # hashes archives\ zips -> docs\data_verification.csv
Add-Step 'prepare_raw'     'src\prepare_raw.py'                           # copy to data\raw, verify, extract (CGMacros, BIG IDEAs)
Add-Step 'bigideas_to_parquet' 'src\bigideas_to_parquet.py'               # streams 36 GB CSV -> 1-min Parquet (522 s on the dev machine per docs\faz_0_rapor.md)
Add-Step 'eda_phase0'        'src\eda_phase0.py'                              # Phase 0 EDA -> results\eda, figures\eda
Add-Step 'prep_phase2'       'src\prep_phase2.py'                             # native CGM, 5-min grid, meals, windows, folds (seed 0)
# Phase 3 baselines
Add-Step 'tabular'         'src\baselines\run_tabular.py' @('--models', 'persist', 'linear', 'ridge_cgm', 'xgb', 'catboost', '--scenarios', 'S1', 'S3')
Add-Step 'neural'          'src\baselines\run_neural.py'                  # lstm, tcn, transformer; S1, S3 (defaults)
Add-Step 'arima'           'src\baselines\run_arima.py'
Add-Step 'physio'          'src\baselines\run_physio.py'
# Phase 4 hybrid model + variants (identical to experiments\queue_phase3_4.ps1)
Add-Step 'hybrid_full'       'src\run_hybrid.py' @('--variant', 'full', '--scenarios', 'S1', 'S3')
Add-Step 'hybrid_ctxmod'     'src\run_hybrid.py' @('--variant', 'ctxmod', '--scenarios', 'S1', 'S3')
Add-Step 'hybrid_neural_ode' 'src\run_hybrid.py' @('--variant', 'neural_ode', '--scenarios', 'S1', 'S3')
foreach ($v in 'no_physloss', 'no_corr', 'no_hyper', 'no_static', 'no_activity') {
    $sc = @('S1'); if ($v -in 'no_physloss', 'no_corr') { $sc = @('S1', 'S3') }
    Add-Step "hybrid_$v" 'src\run_hybrid.py' (@('--variant', $v, '--cfg-from', 'full', '--n-seeds', '1', '--scenarios') + $sc)
}
Add-Step 'hybrid_hba1c' 'src\run_hybrid.py' @('--variant', 'hba1c', '--cfg-from', 'full', '--n-seeds', '1', '--scenarios', 'S1')
# NFP personalisation comparator (H2): kNN on every base model that has S1 predictions -> *__S2_nfp_ctx3 / *__S2_nfp_online
Add-Step 'nfp' 'src\run_nfp.py'
Add-Step 'check_dt'  'src\check_dt.py'                                    # RK4 DT 2.5 vs 1 min -> results\phase4\dt_check.json
Add-Step 'h4'        'src\h4_params.py'                                   # H4 -> results\phase5\h4_*.csv, figures\paper\fig_h4_params
# Phase 5 tables -> results\phase5
Add-Step 'evaluate' 'src\evaluate.py'
# Sensitivity analyses (plan section 8): merge-rule windows, then Libre / merge 0 / merge 60 / incl. future meals
Add-Step 'prep_sensitivity' 'src\prep_sensitivity.py'                    # data\processed\cgmacros_m{0,60}_*
Add-Step 'sensitivity'      'src\run_sensitivity.py'                     # results\phase5\sensitivity*.csv (~85 min on 2 cores)
# S4 second external validation (plan dışı addendum 10). Needs data\external\shanghai\diabetes_datasets.zip extracted to
# data\external\shanghai\raw and the FNDDS CSVs in data\external\fndds\raw (see REPRODUCE.md, section 2)
Add-Step 'prep_shanghai' 'src\prep_shanghai.py'                           # data\processed\shanghai_*, results\s4\food_items.csv
Add-Step 's4_train'      'src\run_s4.py' @('--train')                     # results\preds\s4\*.npz
Add-Step 's4_eval'       'src\run_s4.py' @('--eval')                      # results\s4\s4_*.csv
# Publication figures -> figures\paper (fig1 schema: manuscript\fig_model_schema.py)
Add-Step 'fig_schema' 'manuscript\fig_model_schema.py'
Add-Step 'figures'    'src\figures.py'

$names = @($steps | ForEach-Object { $_.Name })
if ($List) { $names; return }
foreach ($n in @($From, $To)) { if ($n -notin $names) { throw "Unknown step '$n'. Valid: $($names -join ', ')" } }
$iFrom = $names.IndexOf($From); $iTo = $names.IndexOf($To)
if ($iFrom -gt $iTo) { throw "-From '$From' comes after -To '$To'." }

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# ---- optional environment setup ---------------------------------------------------------------------
if ($Setup -and -not $DryRun) {
    if (-not (Test-Path $py)) {
        Write-Host "[setup] creating .venv (python -m venv .venv); the project was developed with Python 3.13.5"
        & python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
    }
    Write-Host '[setup] pip install -r requirements.txt (torch CPU wheel comes from the PyTorch CPU index)'
    $ErrorActionPreference = 'Continue'
    & $py -m pip install --upgrade pip *> (Join-Path $logDir 'reproduce_setup.log')
    & $py -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu *>> (Join-Path $logDir 'reproduce_setup.log')
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($rc -ne 0) { throw "pip install failed (exit $rc); see experiments\logs\reproduce_setup.log" }
}
if (-not (Test-Path $py) -and -not $DryRun) { throw 'Missing .venv. Run .\reproduce.ps1 -Setup first.' }
if (-not (Test-Path (Join-Path $PSScriptRoot 'archives')) -and $iFrom -le $names.IndexOf('prepare_raw') -and -not $DryRun) {
    throw 'archives\ not found: the source archives (CGMacros, BIG IDEAs) must be placed there (see REPRODUCE.md).'
}

# ---- run --------------------------------------------------------------------------------------------
function Invoke-PipelineStep($step) {
    $log = Join-Path $logDir "reproduce_$($step.Name).log"
    $cmd = "$($step.Script) $($step.Args -join ' ')".Trim()
    if ($DryRun) { Write-Host "[dry-run] $($step.Name): python -W ignore $cmd  (BIOMED_THREADS=$env:BIOMED_THREADS)"; return }
    if ($step.Optional -and -not (Test-Path (Join-Path $PSScriptRoot $step.Script))) {
        Write-Host "[skip] $($step.Name): $($step.Script) not found"
        "$(Get-Date -Format s) SKIP $($step.Name) (script missing)" | Out-File -Append -Encoding utf8 (Join-Path $logDir 'reproduce.log')
        return
    }
    Write-Host "$(Get-Date -Format s) [start] $($step.Name)"
    "$(Get-Date -Format s) START $($step.Name)" | Out-File -Append -Encoding utf8 (Join-Path $logDir 'reproduce.log')
    # Windows PowerShell 5.1 turns native stderr into terminating errors under 'Stop'; relax for the call, check the exit code.
    $ErrorActionPreference = 'Continue'
    $argList = @('-W', 'ignore', $step.Script) + $step.Args
    & $py @argList *> $log
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    "$(Get-Date -Format s) END $($step.Name) exit=$rc" | Out-File -Append -Encoding utf8 (Join-Path $logDir 'reproduce.log')
    if ($rc -ne 0) { throw "Step '$($step.Name)' failed (exit $rc). Fix and resume with: .\reproduce.ps1 -From $($step.Name). Log: $log" }
    Write-Host "$(Get-Date -Format s) [done]  $($step.Name)"
}

for ($i = $iFrom; $i -le $iTo; $i++) { Invoke-PipelineStep $steps[$i] }
Write-Host 'Pipeline finished. Tables: results\phase5\*.csv ; predictions: results\preds ; experiment log: experiments\log.csv'
