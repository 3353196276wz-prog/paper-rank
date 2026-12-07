param([int]$Port = 8786)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (Get-Command py.exe -ErrorAction SilentlyContinue) { & py -3 workbench.py serve --port $Port }
    else { & python workbench.py serve --port $Port }
    if ($LASTEXITCODE -ne 0) { throw 'Paper-Agent could not start. See the error above.' }
} finally { Pop-Location }
