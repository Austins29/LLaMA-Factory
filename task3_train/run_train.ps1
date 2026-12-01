<#
Train one run with LLaMA-Factory and log GPU memory + wall time.

Examples (run from anywhere):
  .\run_train.ps1 -Name smoke -Set "max_samples=200","max_steps=20","eval_steps=10"
  .\run_train.ps1 -Name base
  .\run_train.ps1 -Name lr2e-4 -Set "learning_rate=2.0e-4","num_train_epochs=1.0"

-Set takes key=value overrides on top of configs\train_base.yaml.
Outputs go to saves\<Name>\ : adapter, trainer logs, loss plot,
gpu_mem.csv (nvidia-smi every second) and run_info.json.
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [string[]]$Set = @(),
    [string]$Config = "configs\train_base.yaml",
    [string]$Venv = "$HOME\llamafactory\.venv"
)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
. "$Venv\Scripts\Activate.ps1"

$out = "saves\$Name"
New-Item -ItemType Directory -Force $out | Out-Null

# GPU memory in use before training starts (other apps, desktop), so the
# report can show both the raw peak and the peak minus this idle baseline.
$idle = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | Select-Object -First 1)

$memFile = Join-Path (Resolve-Path $out) "gpu_mem.csv"
$smi = Start-Process -FilePath "nvidia-smi" -PassThru -WindowStyle Hidden -ArgumentList @(
    "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits", "-lms", "1000", "-f", "`"$memFile`"")

$overrides = @("output_dir=$($out -replace '\\','/')") + $Set
$start = Get-Date
Write-Host "== $Name : llamafactory-cli train $Config $($overrides -join ' ')"
llamafactory-cli train $Config @overrides 2>&1 | Tee-Object -FilePath "$out\train_log.txt"
$exit = $LASTEXITCODE
$end = Get-Date
Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue

[ordered]@{
    name           = $Name
    config         = $Config
    overrides      = $Set
    exit_code      = $exit
    start          = $start.ToString("s")
    end            = $end.ToString("s")
    wall_seconds   = [math]::Round(($end - $start).TotalSeconds, 1)
    idle_mem_mib   = $idle
    gpu            = ((nvidia-smi --query-gpu=name --format=csv,noheader) | Select-Object -First 1)
} | ConvertTo-Json | Set-Content -Encoding utf8 "$out\run_info.json"

if ($exit -ne 0) { Write-Host "!! $Name failed (exit $exit) - see $out\train_log.txt" -ForegroundColor Red }
else { Write-Host "== $Name done in $([math]::Round(($end - $start).TotalMinutes,1)) min" -ForegroundColor Green }
