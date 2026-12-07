#!/bin/sh
# machine_test.sh — the per-machine test battery and record (Linux / macOS).
#
#   sh tools/machine_test.sh [--python PY] [--label NAME] [--model GGUF] [--out DIR]
#
# One run produces a self-describing directory:
#
#   results/machines/<label>-<utc-stamp>/
#   ├── SUMMARY.md            one page: hardware, verdicts, what ran and what failed
#   ├── hardware.json/.txt    this machine's CPU/RAM/GPU/driver/toolchain (machine_specs.py)
#   ├── functions.json/.txt   which compute functions the card actually exposes
#   ├── gl-floor.txt          GL version/renderer and the engine's own device line
#   ├── gl-devices.json/.txt  every EGL device and the highest core GL it will grant
#   ├── gl-device-caps.json/.txt  per device: extensions, compute/SSBO/image support, limits
#   ├── compute/              INT8 / FP16 / texture / shader-compute measurements
#   │   ├── precision-paths.txt     fp32/fp16/fp8/int8/Q4 × texture and compute
#   │   ├── shader-paths.txt        texture vs GL compute vs OpenCL
#   │   ├── diag-compute-paths.txt  why the compute path is slow, and the fix
#   │   ├── texture-bw.json/.txt     texture fetch bandwidth per EGL device (no GL 4.6 needed)
#   │   ├── core-test.txt           the C++ engine's device-agreement test
#   │   └── neuroware-bench.json    every memory/compute path, machine-readable
#   ├── model-runs/          ollama, llama.cpp, atomic engine, NeuroWare — the
#   │                        fallback chain in order; each records its own result,
#   │                        including failure (set ATOMIC_ENGINE_BIN to include it)
#   ├── readme-tests/        every command in README.md, verbatim
#   └── FAILED.txt           everything that could not run, with the file holding why
#
# The rule: **a step that cannot run is a result, not a skip.** FAILED.txt is a
# first-class output. Read docs/machine-test-protocol.md before adding a machine
# to the sample.

set -u

HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/.." && pwd)
cd "$TREE" || exit 2

PY=""
LABEL=""
MODEL=""
OUT=""
ONLY=""

usage() {
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --python) PY="$2"; shift 2 ;;
        --label)  LABEL="$2"; shift 2 ;;
        --model)  MODEL="$2"; shift 2 ;;
        --out)    OUT="$2"; shift 2 ;;
        --only)   ONLY="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

LABEL=${LABEL:-$(hostname 2>/dev/null || echo host)}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-$TREE/results/machines/$LABEL-$STAMP}

# Prefer the model the project's baseline uses; fall back to the smallest
# fixture, so a weak machine still gets a complete run.
if [ -z "$MODEL" ]; then
    if [ -f "$TREE/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" ]; then
        MODEL="$TREE/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    else
        MODEL=$(ls -S "$TREE"/models/*.gguf 2>/dev/null | tail -1)
    fi
fi

# Python for the planning layer and the GL probes. The carried venv is first
# (it has moderngl/numpy/pyopencl); a bare interpreter still runs everything
# that does not need them, and the gap is recorded in hardware.json.
if [ -z "$PY" ]; then
    for c in "$TREE/.venv-reference/bin/python" "$TREE/.venv/bin/python" python3 python; do
        if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
    done
fi
PY=${PY:-python3}

mkdir -p "$OUT/compute" "$OUT/model-runs" "$OUT/readme-tests"
# FAILED.txt describes one full run. A partial re-run (--only <section>) must not
# wipe it, or the record loses the steps that did not run this time.
if [ -z "$ONLY" ]; then : > "$OUT/FAILED.txt"; fi

fail() { echo "$*" >> "$OUT/FAILED.txt"; echo "  !! $*" >&2; }
say()  { printf '%s\n' "$*"; }

want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

# step <name> <relative output file> -- <command...>
step() {
    _name=$1; _file=$2; shift 2
    [ "${1:-}" = "--" ] && shift
    say "--- $_name ---"
    if "$@" > "$OUT/$_file" 2>&1; then
        say "  ok   $_name"
    else
        say "  FAIL $_name  (see $_file)"
        fail "$_name -> $_file"
    fi
}

say "=== NeuroWare machine test ==="
say "machine : $LABEL"
say "out     : $OUT"
say "python  : $PY"
say "model   : ${MODEL:-none}"
say "started : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
say ""

# --- 1. hardware -------------------------------------------------------------
if want specs; then
    say "--- specs ---"
    if python3 "$HERE/machine_specs.py" --out-dir "$OUT" --tree "$TREE" --label "$LABEL" \
            > "$OUT/specs-run.txt" 2>&1; then
        say "  ok   specs"
    else
        say "  FAIL specs"; fail "specs -> hardware.json"
    fi
fi

# --- 2. card functions -------------------------------------------------------
if want functions; then
    step functions functions.txt -- "$PY" -m neuroware functions
    "$PY" -m neuroware functions --json > "$OUT/functions.json" 2>/dev/null \
        || fail "functions --json -> functions.json"
fi

# --- 3. GL -------------------------------------------------------------------
if want gl; then
    step gl-floor gl-floor.txt -- sh "$HERE/gl-floor-probe.sh"
    step gl-devices gl-devices.txt -- "$PY" "$HERE/gl-device-enum.py"
    "$PY" "$HERE/gl-device-enum.py" --json > "$OUT/gl-devices.json" 2>/dev/null \
        || fail "gl-device-enum --json -> gl-devices.json"
    step gl-device-caps gl-device-caps.txt -- "$PY" "$HERE/gl-device-caps.py"
    "$PY" "$HERE/gl-device-caps.py" --json > "$OUT/gl-device-caps.json" 2>/dev/null \
        || fail "gl-device-caps --json -> gl-device-caps.json"
fi

# --- 4. compute paths --------------------------------------------------------
if want compute; then
    if "$PY" -c "import moderngl" 2>/dev/null; then
        step compute/precision-paths.txt compute/precision-paths.txt -- \
            "$PY" "$HERE/precision_paths.py"
        step compute/shader-paths.txt compute/shader-paths.txt -- \
            "$PY" "$HERE/shader_paths.py"
        step compute/diag-compute-paths.txt compute/diag-compute-paths.txt -- \
            "$PY" "$HERE/diag_compute_paths.py"
    else
        fail "compute probes skipped: $PY has no moderngl (repair .venv-reference; see docs/venv-guide.md)"
    fi
    if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
        step compute/core-test.txt compute/core-test.txt -- sh "$HERE/../core/build.sh" "$MODEL"
    else
        fail "compute/core-test.txt skipped: no GGUF fixture in models/"
    fi
    # Texture-path bandwidth needs no moderngl and no GL 4.6: it picks the EGL
    # device itself, so it is the only probe that can measure a card the engine
    # refuses to open. It runs whether or not the moderngl block above did.
    step compute/texture-bw.txt compute/texture-bw.txt -- "$PY" "$HERE/texture_bw.py"
    "$PY" "$HERE/texture_bw.py" --json > "$OUT/compute/texture-bw.json" 2>/dev/null \
        || fail "texture_bw --json -> compute/texture-bw.json"
    if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
        "$PY" -m neuroware bench -m "$MODEL" --json --out "$OUT/compute/neuroware-bench.json" \
            > "$OUT/compute/neuroware-bench.txt" 2>&1 \
            && say "  ok   compute/neuroware-bench" \
            || { say "  FAIL compute/neuroware-bench"; fail "compute/neuroware-bench -> compute/neuroware-bench.txt"; }
    fi
    # The engine's own throughput: CPU GEMV against the real model. GL is
    # reported as unavailable when it cannot initialise, which is itself a result.
    BENCH_BIN=$(mktemp /tmp/nw-bench.XXXXXX 2>/dev/null || echo /tmp/nw-bench.$$)
    if g++ -std=c++17 -O2 -I "$HERE/../core" "$HERE/../core/bench.cpp" \
              "$HERE/../core/engine.cpp" -o "$BENCH_BIN" -ldl \
              2> "$OUT/compute/core-bench-build.txt"; then
        if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
            if "$BENCH_BIN" "$MODEL" 3 --save "$OUT/compute/core-bench.json" \
                    > "$OUT/compute/core-bench.txt" 2>&1; then
                say "  ok   compute/core-bench"
            else
                say "  FAIL compute/core-bench"; fail "compute/core-bench -> compute/core-bench.txt"
            fi
        else
            fail "compute/core-bench skipped: no GGUF fixture"
        fi
    else
        fail "compute/core-bench: build failed -> compute/core-bench-build.txt"
    fi
    rm -f "$BENCH_BIN"
fi

# --- 5. model runs: ollama, llama.cpp, NeuroWare -----------------------------
if want models; then
    say "--- model-runs/ollama ---"
    if command -v ollama >/dev/null 2>&1; then
        {
            echo "ollama $(ollama --version 2>&1 | head -1)"
            echo "--- ollama list ---"
            ollama list 2>&1
        } > "$OUT/model-runs/ollama.txt"
        OLLAMA_MODEL=$(ollama list 2>/dev/null | awk 'NR==2{print $1; exit}')
        if [ -n "$OLLAMA_MODEL" ]; then
            say "  running ollama $OLLAMA_MODEL"
            if ollama run "$OLLAMA_MODEL" --verbose "Reply with the single word: ok" \
                    > "$OUT/model-runs/ollama-run.txt" 2>&1; then
                say "  ok   model-runs/ollama-run"
            else
                say "  FAIL model-runs/ollama-run"; fail "model-runs/ollama-run -> model-runs/ollama-run.txt"
            fi
        else
            fail "model-runs/ollama-run skipped: no model in 'ollama list'"
        fi
    else
        fail "model-runs/ollama skipped: ollama not installed"
    fi

    say "--- model-runs/llama.cpp ---"
    LD_LIBRARY_PATH="$TREE/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # A locally installed CUDA runtime (e.g. a home-only toolkit install) is not on
    # the loader path by default; without it the binary fails to load and the whole
    # step is lost. Only add it when the directory actually exists.
    for _cud in "$HOME"/cuda-*/lib64 /usr/local/cuda*/lib64; do
        [ -d "$_cud" ] && case ":$LD_LIBRARY_PATH:" in *":$_cud:"*) ;; *) LD_LIBRARY_PATH="$_cud:$LD_LIBRARY_PATH" ;; esac
    done
    export LD_LIBRARY_PATH
    if [ -x "$TREE/bin/llama-cli" ]; then
        "$TREE/bin/llama-cli" --list-devices > "$OUT/model-runs/llamagpp-devices.txt" 2>&1 \
            && say "  ok   model-runs/llamagpp-devices" \
            || { say "  FAIL model-runs/llamagpp-devices"; fail "model-runs/llamagpp-devices -> model-runs/llamagpp-devices.txt"; }
        if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
            if "$TREE/bin/llama-bench" -m "$MODEL" -p 128 -n 16 \
                    > "$OUT/model-runs/llamagpp-bench.txt" 2>&1; then
                say "  ok   model-runs/llamagpp-bench"
            else
                say "  FAIL model-runs/llamagpp-bench"; fail "model-runs/llamagpp-bench -> model-runs/llamagpp-bench.txt"
            fi
        else
            fail "model-runs/llamagpp-bench skipped: no GGUF fixture"
        fi
    else
        fail "model-runs/llama.cpp skipped: bin/llama-cli not present"
    fi

    say "--- model-runs/atomic-engine ---"
    # Atomic Engine (AtomicBot-ai/atomic-engine, branch engine-development) is a
    # llama.cpp fork: SSD-streamed MoE experts, --engine-budget-mib, DSpark drafting.
    # Same llama-server CLI and OpenAI-compatible /v1 API. It still needs a real
    # Metal/CUDA/Vulkan backend, so on hosts where none exists this step must FAIL --
    # that failure is the point of the chain, so it is recorded either way.
    ATOMIC_BIN="${ATOMIC_ENGINE_BIN:-}"
    [ -n "$ATOMIC_BIN" ] || ATOMIC_BIN=$(command -v atomic-engine 2>/dev/null || true)
    if [ -z "$ATOMIC_BIN" ] || [ ! -x "$ATOMIC_BIN" ]; then
        {
            echo "NOT PROBED: no atomic-engine binary available."
            echo "set ATOMIC_ENGINE_BIN=/path/to/llama-server to include it"
            echo "contract: llama-server CLI + OpenAI-compatible /v1 + --engine-budget-mib"
            echo "repo: https://github.com/AtomicBot-ai/atomic-engine (branch engine-development)"
        } > "$OUT/model-runs/atomic-engine.txt"
        fail "model-runs/atomic-engine not probed: no binary (ATOMIC_ENGINE_BIN unset)"
    elif [ -z "${MODEL:-}" ] || [ ! -f "${MODEL:-}" ]; then
        fail "model-runs/atomic-engine skipped: no GGUF fixture"
    else
        "$ATOMIC_BIN" --list-devices > "$OUT/model-runs/atomic-devices.txt" 2>&1 \
            && say "  ok   model-runs/atomic-devices" \
            || { say "  FAIL model-runs/atomic-devices"; fail "model-runs/atomic-devices -> model-runs/atomic-devices.txt"; }

        ATOMIC_PORT=8097
        ATOMIC_BUDGET_MIB="${ATOMIC_BUDGET_MIB:-4096}"
        : > "$OUT/model-runs/atomic-run.txt"
        "$ATOMIC_BIN" -m "$MODEL" --port "$ATOMIC_PORT" \
                --engine-budget-mib "$ATOMIC_BUDGET_MIB" \
                --temp 0 --no-warmup > "$OUT/model-runs/atomic-server.log" 2>&1 &
        ATOMIC_PID=$!
        ready=""
        i=0
        while [ "$i" -lt 60 ]; do
            if ! kill -0 "$ATOMIC_PID" 2>/dev/null; then break; fi
            if "$PY" -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$ATOMIC_PORT/health',timeout=2).read()" >/dev/null 2>&1; then
                ready=1; break
            fi
            i=$((i + 1)); sleep 2
        done
        if [ -n "$ready" ]; then
            if "$PY" -c "
import json,urllib.request
req=urllib.request.Request('http://127.0.0.1:$ATOMIC_PORT/completion',
    data=json.dumps({'prompt':'Reply with the single word: ok','n_predict':8,'temperature':0}).encode(),
    headers={'Content-Type':'application/json'})
print(urllib.request.urlopen(req,timeout=120).read().decode())
" > "$OUT/model-runs/atomic-completion.json" 2>&1; then
                say "  ok   model-runs/atomic-completion"
            else
                say "  FAIL model-runs/atomic-completion"; fail "model-runs/atomic-completion -> model-runs/atomic-completion.json"
            fi
        else
            {
                echo "FAILED TO START within 120 s (budget ${ATOMIC_BUDGET_MIB} MiB, port $ATOMIC_PORT)."
                echo "server log: model-runs/atomic-server.log"
                sed -n '1,40p' "$OUT/model-runs/atomic-server.log" 2>/dev/null
            } > "$OUT/model-runs/atomic-completion.txt"
            fail "model-runs/atomic-completion: server did not become healthy -> model-runs/atomic-completion.txt"
        fi
        kill "$ATOMIC_PID" 2>/dev/null
        wait "$ATOMIC_PID" 2>/dev/null
    fi

    say "--- model-runs/neuroware ---"
    if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
        "$PY" -m neuroware plan -m "$MODEL" > "$OUT/model-runs/neuroware-plan.txt" 2>&1 \
            && say "  ok   model-runs/neuroware-plan" \
            || { say "  FAIL model-runs/neuroware-plan"; fail "model-runs/neuroware-plan -> model-runs/neuroware-plan.txt"; }
        "$PY" -m neuroware run -m "$MODEL" --dry-run > "$OUT/model-runs/neuroware-run-dry.txt" 2>&1 \
            && say "  ok   model-runs/neuroware-run-dry" \
            || { say "  FAIL model-runs/neuroware-run-dry"; fail "model-runs/neuroware-run-dry -> model-runs/neuroware-run-dry.txt"; }
    else
        fail "model-runs/neuroware skipped: no GGUF fixture"
    fi
fi

# --- 6. the commands in README.md, verbatim ----------------------------------
if want readme; then
    step readme/probe.txt readme-tests/probe.txt -- "$PY" -m neuroware probe
    "$PY" -m neuroware probe --json --out "$OUT/readme-tests/probe.json" >/dev/null 2>&1 \
        || fail "readme probe --json -> readme-tests/probe.json"
    if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
        step readme/plan.txt readme-tests/plan.txt -- "$PY" -m neuroware plan -m "$MODEL"
        step readme/tiers.txt readme-tests/tiers.txt -- "$PY" -m neuroware tiers -m "$MODEL"
        step readme/bandwidth.txt readme-tests/bandwidth.txt -- "$PY" -m neuroware bandwidth -m "$MODEL"
        step readme/bench.txt readme-tests/bench.txt -- "$PY" -m neuroware bench -m "$MODEL"
        step readme/run-dry.txt readme-tests/run-dry.txt -- "$PY" -m neuroware run -m "$MODEL" --dry-run
        if [ -f "$TREE/models/imatrix.gguf" ]; then
            step readme/promote.txt readme-tests/promote.txt -- "$PY" -m neuroware promote \
                -t "$TREE/models/imatrix.gguf" -m "$MODEL" --vram-gb 3
        else
            fail "readme/promote skipped: no models/imatrix.gguf routing trace"
        fi
    else
        fail "readme model commands skipped: no GGUF fixture"
    fi
fi

# --- 7. summary --------------------------------------------------------------
if want summary; then
    say "--- summary ---"
    if python3 "$HERE/machine_summary.py" "$OUT" > "$OUT/summary-run.txt" 2>&1; then
        say "  ok   summary"
    else
        say "  FAIL summary"; fail "summary -> SUMMARY.md"
    fi
fi

say ""
say "=== done -> $OUT ==="
if [ -s "$OUT/FAILED.txt" ]; then
    say "could not run:"
    sed 's/^/  /' "$OUT/FAILED.txt"
    exit 1
fi
exit 0
