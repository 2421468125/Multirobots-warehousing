param([string]$Config = (Join-Path $PSScriptRoot 'configs/demo-mini.json'), [int]$Port = 0, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path $python)) { throw 'Install the project environment first; see docs/SEAC-QUICKSTART.md.' }
$opts = @('--config', $Config, '--port', $Port)
if ($NoBrowser) { $opts += '--no-browser' }
& $python -u (Join-Path $PSScriptRoot 'visualization/warehouse_dashboard.py') @opts
exit $LASTEXITCODE
