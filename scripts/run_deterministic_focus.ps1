#Requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateRange(1,20)][int]$Workers = 4,
    [switch]$Smoke,
    [string]$Source = 'paspi-confirmatory',
    [string]$Output = ''
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
if ($Output -eq '') {
    $prefix = if ($Smoke) { 'deterministic-focus-smoke-' } else { 'deterministic-focus-' }
    $Output = $prefix + (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss')
}
if ($Source -notmatch '^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*$' -or $Output -notmatch '^[A-Za-z0-9_-]+$') {
    throw 'Source must be a relative path inside results; Output must be a new directory name.'
}
if (-not (Test-Path "results/$Source/protocol_frozen.json")) { throw "Extract the original archive into results/$Source first." }
if (Test-Path "results/$Output") { throw "Refusing to overwrite results/$Output" }
$runner = (Resolve-Path 'scripts/research_deterministic_focus.py').Path
# Preserve metadata separately; the Python runner refuses a pre-existing output directory.
$engine = & docker info --format '{{json .}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker engine unavailable' }
$engine | Set-Content -Encoding UTF8 "results/$Output-docker-info.json"
& docker compose version | Set-Content -Encoding UTF8 "results/$Output-compose-version.txt"
if ($LASTEXITCODE -ne 0) { throw 'Docker Compose unavailable' }
# Reuse the existing final-algorithms image that created the original joblib models.
# --pull never avoids downloading a replacement image. Do not rebuild unless necessary.
$dockerArgs = @('compose','-f','docker-compose.ran-gym.yml','run','--rm','--pull','never',
    '--entrypoint','python','-v',"${runner}:/workspace/research_deterministic_focus.py:ro",
    'ran-gym-campaign-test','/workspace/research_deterministic_focus.py',
    '--source',"/workspace/results/$Source",'--output',"/workspace/results/$Output",'--workers',[string]$Workers)
if ($Smoke) { $dockerArgs += '--smoke' }
& docker @dockerArgs
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed; preserve the partial output and inspect the error.' }
Write-Host "Results: results/$Output/summary.json"
Write-Host "Rankings: results/$Output/rankings.csv"
