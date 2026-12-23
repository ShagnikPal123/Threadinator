# Checks the Windows build on a real PC. Reads model files, runs the engine on 127.0.0.1 only,
# changes nothing, installs nothing. Everything it prints is also saved in windows-check.txt.
#   powershell -ExecutionPolicy Bypass -File windows-check.ps1 -Engine FOLDER -Model FILE.gguf
param([Parameter(Mandatory)][string]$Engine, [Parameter(Mandatory)][string]$Model)
Set-Location $PSScriptRoot
$log = "windows-check.txt"
$folder = Split-Path $Model
"Threadinator Windows check, $(Get-Date -Format s)" | Tee-Object $log
foreach ($dial in "low", "medium", "high", "max") {
    "`n== $dial" | Tee-Object $log -Append
    .\thr-check.exe --dial $dial --engine $Engine $folder 2>&1 | Tee-Object $log -Append
}
"`n== our own estimate, without the engine" | Tee-Object $log -Append
Remove-Item Env:THR_ENGINE -ErrorAction SilentlyContinue
.\thr-check.exe $folder 2>&1 | Tee-Object $log -Append
"`n== other programs: what the app sees in 10 seconds" | Tee-Object $log -Append
.\thr-watch.exe 10 2>&1 | Tee-Object $log -Append
"`n== graphics memory in use, as the driver counts it" | Tee-Object $log -Append
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv 2>&1 | Tee-Object $log -Append
}
"`n== engine: start, chat, stop, chat too long, crash, broken file" | Tee-Object $log -Append
$env:THR_ENGINE = $Engine
$env:THR_MODEL = $Model
.\engine-test.exe --nocapture --test-threads 1 2>&1 | Tee-Object $log -Append
$left = @(Get-Process llama-server -ErrorAction SilentlyContinue).Count
"`nEngines still running (should be the same number as before the check): $left" | Tee-Object $log -Append
