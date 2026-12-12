# Run in an environment with the packages in requirements.txt.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path cache\tmp | Out-Null
$env:TEMP = (Resolve-Path cache\tmp).Path
$env:TMP = $env:TEMP
$env:TORCH_HOME = Join-Path $PSScriptRoot 'cache\torch'
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$python = if (Test-Path '.venv\Scripts\python.exe') {'.venv\Scripts\python.exe'} else {'python'}
foreach ($module in 'cinerank.run','cinerank.robustness','cinerank.build','cinerank.parity') {
    & $python -m $module
    if ($LASTEXITCODE -ne 0) { throw "Failed to run $module" }
}
Write-Output 'Open artifacts\CineRank.html locally.'
