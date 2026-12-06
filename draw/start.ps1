[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8765,

    [string]$PythonPath = (Join-Path $PSScriptRoot '.venv\Scripts\python.exe'),

    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = (Get-Command $PythonPath -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    if (-not $python) {
        throw "Python executable not found: $PythonPath. Pass -PythonPath with a Python environment that has requirements.txt installed."
    }

    if (-not $SkipBuild) {
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend build failed (exit code $LASTEXITCODE)."
        }
    }

    if (-not (Test-Path -LiteralPath 'dist/index.html' -PathType Leaf)) {
        throw 'Frontend build is missing. Run this script without -SkipBuild.'
    }

    Write-Host "Draw preview: http://127.0.0.1:$Port/ (Ctrl+C to stop)"
    & $python -m uvicorn backend.preview:app --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) {
        throw "Preview server exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
