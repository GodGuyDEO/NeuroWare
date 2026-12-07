# machine_test.ps1 — the per-machine test battery and record (Windows).
#
#   powershell -ExecutionPolicy Bypass -File tools\machine_test.ps1 [-Python PY] [-Label NAME] [-Model GGUF] [-Out DIR]
#
# Same record layout as tools/machine_test.sh; read docs/machine-test-protocol.md.
# Windows notes:
#   * the GL probes are Python/moderngl, exactly as on Linux;
#   * tools\gl-device-enum.py is Linux/EGL only and is recorded as skipped here;
#   * tools\glprobe-win.ps1 answers the GL-floor question instead;
#   * core\build_win.bat builds the engine when MSVC is present, otherwise the
#     standalone mingw-w64 link line in core\engine-status.md is used.
#
# NOTE: this script has not been run on a Windows target from this session.
# Treat its first real run as the test of the script itself and record what
# fails. The Linux path (machine_test.sh) is the verified one.

param(
    [string]$Python = "",
    [string]$Label = "",
    [string]$Model = "",
    [string]$Out = "",
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Tree = Split-Path -Parent $Here
Set-Location $Tree

if (-not $Label) { $Label = $env:COMPUTERNAME }
if (-not $Out) {
    $Out = Join-Path $Tree ("results\machines\{0}-{1}" -f $Label, (Get-Date -Format "yyyyMMddTHHmmssZ"))
}
if (-not $Model) {
    $pref = Join-Path $Tree "models\qwen2.5-0.5b-instruct-q4_k_m.gguf"
    if (Test-Path $pref) { $Model = $pref }
    else {
        $Model = Get-ChildItem (Join-Path $Tree "models\*.gguf") -ErrorAction SilentlyContinue |
                 Sort-Object Length | Select-Object -First 1 -ExpandProperty FullName
    }
}
if (-not $Python) {
    foreach ($c in @((Join-Path $Tree ".venv-reference\Scripts\python.exe"),
                     (Join-Path $Tree ".venv\Scripts\python.exe"), "python")) {
        if (-not $c) { continue }
        if ($c -like "*.exe") { if (Test-Path $c) { $Python = $c; break } }
        elseif (Get-Command $c -ErrorAction SilentlyContinue) { $Python = $c; break }
    }
}
if (-not $Python) { $Python = "python" }

New-Item -ItemType Directory -Force -Path $Out, (Join-Path $Out "compute"),
    (Join-Path $Out "model-runs"), (Join-Path $Out "readme-tests") | Out-Null
$Failed = Join-Path $Out "FAILED.txt"
"" | Set-Content -Path $Failed -Encoding utf8

function Say($m) { Write-Host $m }
function Fail($m) { Add-Content -Path $Failed -Value $m; Write-Host "  !! $m" }

function Want($name) { return ($Only -eq "" -or $Only -eq $name) }

# Step-Run <name> <relative file> <command...>  -- last arg is the command array
function Step-Run($name, $file, [scriptblock]$cmd) {
    Say "--- $name ---"
    try {
        & $cmd *> (Join-Path $Out $file)
        if ($LASTEXITCODE -eq 0) { Say "  ok   $name" }
        else { Say "  FAIL $name  (see $file)"; Fail "$name -> $file" }
    } catch {
        Say "  FAIL $name  (see $file)"; Fail "$name -> $file`: $_"
    }
}

Say "=== NeuroWare machine test (Windows) ==="
Say "machine : $Label"
Say "out     : $Out"
Say "python  : $Python"
Say "model   : $Model"
Say ""

if (Want "specs") {
    Say "--- specs ---"
    & $Python (Join-Path $Here "machine_specs.py") --out-dir $Out --tree $Tree --label $Label `
        > (Join-Path $Out "specs-run.txt") 2>&1
    if ($LASTEXITCODE -eq 0) { Say "  ok   specs" } else { Say "  FAIL specs"; Fail "specs -> hardware.json" }
}

if (Want "functions") {
    Step-Run "functions" "functions.txt" { & $Python -m neuroware functions }
    & $Python -m neuroware functions --json > (Join-Path $Out "functions.json") 2>$null
    if ($LASTEXITCODE -ne 0) { Fail "functions --json -> functions.json" }
}

if (Want "gl") {
    if (Test-Path (Join-Path $Here "glprobe-win.ps1")) {
        Step-Run "gl-floor" "gl-floor.txt" { & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here "glprobe-win.ps1") }
    } else { Fail "gl-floor skipped: tools\glprobe-win.ps1 not present" }
    Step-Run "gl-devices" "gl-devices.txt" { & $Python (Join-Path $Here "gl-device-enum.py") }
}

if (Want "compute") {
    $hasGL = & $Python -c "import moderngl" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Step-Run "compute/precision-paths" "compute\precision-paths.txt" { & $Python (Join-Path $Here "precision_paths.py") }
        Step-Run "compute/shader-paths" "compute\shader-paths.txt" { & $Python (Join-Path $Here "shader_paths.py") }
        Step-Run "compute/diag-compute-paths" "compute\diag-compute-paths.txt" { & $Python (Join-Path $Here "diag_compute_paths.py") }
    } else {
        Fail "compute probes skipped: $Python has no moderngl (see docs\windows-benchmark-setup.md)"
    }
    if ($Model -and (Test-Path $Model)) {
        Step-Run "compute/core-test" "compute\core-test.txt" { & cmd /c (Join-Path $Here "..\core\build_win.bat") $Model }
    } else { Fail "compute/core-test skipped: no GGUF fixture" }
    if ($Model -and (Test-Path $Model)) {
        Step-Run "compute/neuroware-bench" "compute\neuroware-bench.txt" {
            & $Python -m neuroware bench -m $Model --json --out (Join-Path $Out "compute\neuroware-bench.json")
        }
    }
    # Not wired up for Windows yet: `core/build_win.bat` builds and self-tests,
    # but the bench link line (mingw, static) is not scripted here. Add it when a
    # Windows target is available rather than guess.
}

if (Want "models") {
    Say "--- model-runs/ollama ---"
    $oll = Get-Command ollama -ErrorAction SilentlyContinue
    if ($oll) {
        "ollama $((ollama --version 2>&1 | Select-Object -First 1))" | Set-Content (Join-Path $Out "model-runs\ollama.txt")
        ollama list 2>&1 | Add-Content (Join-Path $Out "model-runs\ollama.txt")
        $om = (ollama list 2>$null | Select-Object -Skip 1 | Select-Object -First 1) -split '\s+' | Select-Object -First 1
        if ($om) {
            ollama run $om --verbose "Reply with the single word: ok" > (Join-Path $Out "model-runs\ollama-run.txt") 2>&1
            if ($LASTEXITCODE -eq 0) { Say "  ok   model-runs/ollama-run" }
            else { Say "  FAIL model-runs/ollama-run"; Fail "model-runs/ollama-run -> model-runs\ollama-run.txt" }
        } else { Fail "model-runs/ollama-run skipped: no model in 'ollama list'" }
    } else { Fail "model-runs/ollama skipped: ollama not installed" }

    Say "--- model-runs/llama.cpp ---"
    $cli = Join-Path $Tree "bin\llama-cli.exe"
    if (Test-Path $cli) {
        Step-Run "model-runs/llamagpp-devices" "model-runs\llamagpp-devices.txt" { & $cli --list-devices }
        if ($Model -and (Test-Path $Model)) {
            Step-Run "model-runs/llamagpp-bench" "model-runs\llamagpp-bench.txt" { & (Join-Path $Tree "bin\llama-bench.exe") -m $Model -p 128 -n 16 }
        } else { Fail "model-runs/llamagpp-bench skipped: no GGUF fixture" }
    } else { Fail "model-runs/llama.cpp skipped: bin\llama-cli.exe not present" }

    Say "--- model-runs/neuroware ---"
    if ($Model -and (Test-Path $Model)) {
        Step-Run "model-runs/neuroware-plan" "model-runs\neuroware-plan.txt" { & $Python -m neuroware plan -m $Model }
        Step-Run "model-runs/neuroware-run-dry" "model-runs\neuroware-run-dry.txt" { & $Python -m neuroware run -m $Model --dry-run }
    } else { Fail "model-runs/neuroware skipped: no GGUF fixture" }
}

if (Want "readme") {
    Step-Run "readme/probe" "readme-tests\probe.txt" { & $Python -m neuroware probe }
    if ($Model -and (Test-Path $Model)) {
        Step-Run "readme/plan" "readme-tests\plan.txt" { & $Python -m neuroware plan -m $Model }
        Step-Run "readme/tiers" "readme-tests\tiers.txt" { & $Python -m neuroware tiers -m $Model }
        Step-Run "readme/bandwidth" "readme-tests\bandwidth.txt" { & $Python -m neuroware bandwidth -m $Model }
        Step-Run "readme/bench" "readme-tests\bench.txt" { & $Python -m neuroware bench -m $Model }
        Step-Run "readme/run-dry" "readme-tests\run-dry.txt" { & $Python -m neuroware run -m $Model --dry-run }
    } else { Fail "readme model commands skipped: no GGUF fixture" }
}

if (Want "summary") {
    Say "--- summary ---"
    & $Python (Join-Path $Here "machine_summary.py") $Out > (Join-Path $Out "summary-run.txt") 2>&1
    if ($LASTEXITCODE -eq 0) { Say "  ok   summary" } else { Say "  FAIL summary"; Fail "summary -> SUMMARY.md" }
}

Say ""
Say "=== done -> $Out ==="
if ((Get-Item $Failed).Length -gt 0) {
    Say "could not run:"
    Get-Content $Failed | ForEach-Object { Say "  $_" }
    exit 1
}
exit 0
