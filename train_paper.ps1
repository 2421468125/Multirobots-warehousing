# Budgeted legacy tiny-v1 baseline. Never restart the historical 40M job implicitly.
param([ValidateRange(0,1000000)][int]$Seed = 0,
      [ValidateRange(100000,5000000)][int]$Steps = 1000000)
$ErrorActionPreference = 'Stop'
if ($Steps % 100000 -ne 0) { throw 'Use a multiple of 100,000 joint steps (maximum 5,000,000).' }
Push-Location $PSScriptRoot
try {
    $py = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    $interval = if ($Steps % 1000000 -eq 0) { 1000000 } else { 100000 }
    $old = "runs/paper-tiny-s$Seed"
    $haveOld = $true
    for ($s = $interval; $s -le $Steps; $s += $interval) {
        if (-not (Test-Path "$old/step_$s.pt")) { $haveOld = $false; break }
    }
    if ($haveOld) {
        Write-Host "Reusing existing frozen snapshots up to $Steps; no GPU training."
        $run = $old
    } else {
        $run = "runs/budget-tiny-s$Seed-$Steps"
        $active = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*warehouse_train.py*' -and $_.CommandLine -match ('--out\s+"?' + [regex]::Escape($run) + '(?=["\s]|$)') }
        if ($active) { throw "Training directory already active: $run" }
        $resumeArgs = @()
        if (Test-Path "$run/resume.pt") { $resumeArgs = @('--resume', "$run/resume.pt") }
        & $py -u training/warehouse_train.py --env-id rware-tiny-4ag-v1 --device cuda --seed $Seed --steps $Steps --num-envs 4 --rollout-steps 5 --checkpoint-every $interval --resume-every 100000 --log-every 20000 --out $run @resumeArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $py -u training/paper_select.py --run $run --budget $Steps --interval $interval
    exit $LASTEXITCODE
} finally { Pop-Location }
