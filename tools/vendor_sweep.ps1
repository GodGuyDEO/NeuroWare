# One-command cross-vendor sweep. Windows (PowerShell 5.1+).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\vendor_sweep.ps1
#
# Writes results\sweep-<host>-<date>\ with the raw output of every probe that
# could run, and a FAILED.txt naming the ones that could not. A refusal is a
# useful record - it marks a boundary of the sample - so nothing is skipped
# silently. Read docs/cross-vendor-sampling.md first.

$ErrorActionPreference = 'Continue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Tree = Split-Path -Parent $Here
$Out  = Join-Path $Tree ("results\sweep-{0}-{1}" -f $env:COMPUTERNAME, (Get-Date -Format 'yyyyMMddTHHmmssZ'))
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# Prefer a local venv, then any Python. Missing environment is recorded, not fatal.
$Py = $null
foreach ($c in @('D:\nwvenv\Scripts\python.exe', '.venv\Scripts\python.exe', 'python')) {
    if ($c -like '*:*' -and (Test-Path $c)) { $Py = $c; break }
    if (Get-Command $c -ErrorAction SilentlyContinue) { $Py = (Get-Command $c).Source; break }
}

"" | Set-Content (Join-Path $Out 'FAILED.txt')
function Fail($m) {
    Add-Content (Join-Path $Out 'FAILED.txt') $m
    Write-Output "  !! $m"
}

# --- environment ---------------------------------------------------------
$env = @()
$env += "host        : $env:COMPUTERNAME"
$env += "date        : $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))"
$env += "os          : $((Get-CimInstance Win32_OperatingSystem).Caption) $((Get-CimInstance Win32_OperatingSystem).Version)"
$env += "cpu         : $((Get-CimInstance Win32_Processor).Name)"
$env += "ram         : $([math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)) GB"
$env += "python      : $(if ($Py) { $Py } else { 'none' })"
$env += "--- VideoController ---"
Get-CimInstance Win32_VideoController | ForEach-Object {
    $env += ("{0} | driver {1} | {2} bytes" -f $_.Name, $_.DriverVersion, $_.AdapterRAM)
}
$env | Set-Content (Join-Path $Out 'env.txt')

Write-Output "=== sweep -> $Out ==="

Write-Output "--- GL floor ---"
if (Test-Path (Join-Path $Here 'glprobe-win.ps1')) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here 'glprobe-win.ps1') |
        Tee-Object -FilePath (Join-Path $Out 'gl-floor.txt') |
        Select-String -Pattern 'GL_VERSION|GL_RENDERER|ARB_compute' | Select-Object -First 4
}

if (-not $Py) {
    Fail "no python found; install Python 3.13 and pip install moderngl numpy (see docs/cross-vendor-sampling.md)"
} else {
    foreach ($tool in @('shader_paths', 'diag_compute_paths', 'precision_paths')) {
        Write-Output "--- $tool ---"
        & $Py (Join-Path $Here "$tool.py") *>&1 |
            Tee-Object -FilePath (Join-Path $Out "$tool.txt") |
            Select-Object -Last 4
        if ($LASTEXITCODE -ne 0) { Fail "$tool.py failed (see $tool.txt)" }
    }

    Write-Output "--- neuroware bench ---"
    $model = Get-ChildItem (Join-Path $Tree 'models\*.gguf') -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($model) {
        Push-Location $Tree
        & $Py -m neuroware bench -m $model.FullName --json --out (Join-Path $Out 'bench.json') *>&1 |
            Tee-Object -FilePath (Join-Path $Out 'bench.txt') | Select-Object -Last 3
        if ($LASTEXITCODE -ne 0) { Fail "neuroware bench failed (see bench.txt)" }
        Pop-Location
    } else {
        Fail "no GGUF fixture in models\; skipped neuroware bench"
    }
}

Write-Output ""
Write-Output "done -> $Out"
if ((Get-Item (Join-Path $Out 'FAILED.txt')).Length -gt 0) {
    Write-Output "failures:"
    Get-Content (Join-Path $Out 'FAILED.txt')
}
