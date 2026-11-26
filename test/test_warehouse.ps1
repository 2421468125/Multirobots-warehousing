# Run from the workspace in PowerShell 7 after installing the local uv environment.
param([ValidateRange(20, 2147483647)][int]$TrainingSteps = 100000,
      [ValidateRange(1, 10000)][int]$EvalEpisodes = 32)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    $run = 'runs/' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
    function Invoke-ProjectPython {
        & $python -u @args
        if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE; stopping the experiment." }
    }
    Invoke-ProjectPython -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
    Write-Host "Smoke test then short training. Results: $run"
    Invoke-ProjectPython training/measure_gpu.py --csv "$run/smoke-gpu.csv" -- training/warehouse_train.py --steps 2000 --seed 0 --device cuda --out "$run/smoke"
    Invoke-ProjectPython training/warehouse_eval.py --checkpoint "$run/smoke/final.pt" --episodes 2 --seed 8000 --out "$run/smoke/eval.csv"
    Invoke-ProjectPython training/measure_gpu.py --csv "$run/train-gpu.csv" -- training/warehouse_train.py --steps $TrainingSteps --seed 0 --device cuda --out "$run/train" --log-every 10000
    Invoke-ProjectPython training/warehouse_eval.py --checkpoint "$run/train/final.pt" --episodes $EvalEpisodes --seed 10000 --out "$run/train/eval.csv"
    Write-Host "Finished. Episode pairs: $run/train/eval.csv; GPU samples: $run/train-gpu.csv"
} finally { Pop-Location }
