# run-tests.ps1 - the one command. Checks the PC, then tests the models.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\run-tests.ps1                 (both models)
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\run-tests.ps1 glimmer         (one model)
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\run-tests.ps1 glimmer --quick (short trial)
#
# Nothing is downloaded until it has shown the sizes and you have typed yes.
# Stop it any time with Ctrl+C. Run the same command again and it carries on where it stopped.

$here = $PSScriptRoot
$python = $null
foreach ($try in @(@('py', '-3'), @('python'))) {
    if (-not (Get-Command $try[0] -ErrorAction SilentlyContinue)) { continue }
    $more = @($try | Select-Object -Skip 1)
    $v = & $try[0] @more -c 'import sys; print(sys.version_info >= (3, 9))' 2>$null
    if ("$v".Trim() -eq 'True') { $python = $try; break }
}
if (-not $python) {
    Write-Host 'Python 3.9 or newer is needed. Install it with this command, open a new window, and run this again:'
    Write-Host '  winget install Python.Python.3.13'
    exit 1
}
$results = Join-Path $here 'results'
if (-not (Test-Path $results)) { [void](New-Item -ItemType Directory $results) }
& (Join-Path $here 'pc-check.ps1') -OutDir $results
$more = @($python | Select-Object -Skip 1)
& $python[0] @more (Join-Path $here 'bench.py') @args
exit $LASTEXITCODE
