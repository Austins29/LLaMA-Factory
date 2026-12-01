<#
Offline action accuracy (+ inference time/memory) for a trained run or the
untuned base model.

  .\predict.ps1 -Run base                # fine-tuned adapter in saves\base
  .\predict.ps1 -Run base -Split heldout # final unseen-scene numbers
  .\predict.ps1 -Run base_model          # pretrained prompting baseline, no adapter

Writes saves\<Run>\predict_<Split>\ with generated_predictions.jsonl,
gpu_mem.csv, run_info.json and accuracy.json.
#>
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [ValidateSet("val", "test", "heldout")][string]$Split = "val",
    [int]$MaxSamples = 0,
    [string]$Venv = "$HOME\llamafactory\.venv"
)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
. "$Venv\Scripts\Activate.ps1"

$out = "saves\$Run\predict_$Split"
New-Item -ItemType Directory -Force $out | Out-Null
$outFwd = $out -replace '\\', '/'

$yaml = @"
model_name_or_path: Qwen/Qwen3-VL-2B-Instruct
image_max_pixels: 200704
trust_remote_code: true
stage: sft
do_predict: true
finetuning_type: lora
dataset_dir: ../vln_h4
eval_dataset: vln_$Split
template: qwen3_vl_nothink
cutoff_len: 512
preprocessing_num_workers: 4
dataloader_num_workers: 0
output_dir: $outFwd
overwrite_output_dir: true
report_to: none
per_device_eval_batch_size: 8
predict_with_generate: true
do_sample: false
max_new_tokens: 8
bf16: true
"@
if ($Run -ne "base_model") {
    if (-not (Test-Path "saves\$Run\adapter_config.json")) { throw "No adapter found in saves\$Run" }
    $yaml += "`nadapter_name_or_path: saves/$Run"
}
if ($MaxSamples -gt 0) { $yaml += "`nmax_samples: $MaxSamples" }
$cfg = "$out\predict.yaml"
[IO.File]::WriteAllText((Join-Path (Resolve-Path $out) "predict.yaml"), $yaml)  # UTF-8 without BOM

$idle = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | Select-Object -First 1)
$memFile = Join-Path (Resolve-Path $out) "gpu_mem.csv"
$smi = Start-Process -FilePath "nvidia-smi" -PassThru -WindowStyle Hidden -ArgumentList @(
    "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits", "-lms", "1000", "-f", "`"$memFile`"")

$start = Get-Date
llamafactory-cli train $cfg 2>&1 | Tee-Object -FilePath "$out\predict_log.txt"
$exit = $LASTEXITCODE
$end = Get-Date
Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue

[ordered]@{
    run = $Run; split = $Split; exit_code = $exit
    wall_seconds = [math]::Round(($end - $start).TotalSeconds, 1)
    idle_mem_mib = $idle
} | ConvertTo-Json | Set-Content -Encoding utf8 "$out\run_info.json"

if ($exit -eq 0) { python accuracy.py "$out\generated_predictions.jsonl" }
else { Write-Host "!! prediction failed (exit $exit) - see $out\predict_log.txt" -ForegroundColor Red }
