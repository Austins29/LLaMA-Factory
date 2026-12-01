<#
Hyperparameter sweep: one change at a time from the baseline
(lr 1e-4, LoRA rank 16), 1 epoch each to keep it affordable.
Runs back to back; a failed run does not stop the rest.
Afterwards:  python summarize_runs.py
#>
param([string]$Venv = "$HOME\llamafactory\.venv")
Set-Location $PSScriptRoot

$runs = [ordered]@{
    "sw_lr5e-5" = @("learning_rate=5.0e-5")
    "sw_lr1e-4" = @("learning_rate=1.0e-4")   # reference point
    "sw_lr2e-4" = @("learning_rate=2.0e-4")
    "sw_r8"     = @("lora_rank=8",  "lora_alpha=16")
    "sw_r32"    = @("lora_rank=32", "lora_alpha=64")
}

foreach ($name in $runs.Keys) {
    if (Test-Path "saves\$name\adapter_model.safetensors") {
        Write-Host "-- skipping $name (already finished)"; continue
    }
    $set = @("num_train_epochs=1.0") + $runs[$name]
    & .\run_train.ps1 -Name $name -Set $set -Venv $Venv
}
python summarize_runs.py
