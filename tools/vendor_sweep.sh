#!/bin/sh
# One-command cross-vendor sweep. Linux / macOS.
#
#   sh tools/vendor_sweep.sh
#
# Writes results/sweep-<host>-<date>/ with the raw output of every probe that
# could run, and a FAILED.txt naming the ones that could not. A refusal is a
# useful record - it marks a boundary of the sample - so nothing is skipped
# silently. Read docs/cross-vendor-sampling.md first.

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/.." && pwd)
OUT="$TREE/results/sweep-$(hostname 2>/dev/null || echo host)-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"

# Prefer the carried environment (has moderngl + numpy); fall back to a local
# venv, then to any python3. A missing environment is recorded, not fatal.
PY=""
for c in .venv-reference/bin/python .venv/bin/python python3; do
    if [ -x "$TREE/$c" ] || command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done

: > "$OUT/FAILED.txt"
fail() { echo "$*" >> "$OUT/FAILED.txt"; echo "  !! $*"; }

{
    echo "host        : $(hostname 2>/dev/null)"
    echo "date        : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "os          : $(uname -s -r -m 2>/dev/null)"
    echo "cpu         : $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')"
    echo "ram         : $(awk '/MemTotal/{printf "%.1f GB\n", $2/1048576}' /proc/meminfo 2>/dev/null)"
    echo "python      : ${PY:-none}"
    for t in lspci glxinfo; do
        command -v $t >/dev/null 2>&1 && echo "$t=$(command -v $t)"
    done
    if command -v lspci >/dev/null 2>&1; then
        echo "--- VGA ---"
        lspci 2>/dev/null | grep -iE 'vga|3d|display' || true
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "--- nvidia-smi ---"
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
    fi
} > "$OUT/env.txt"

echo "=== sweep -> $OUT ==="

echo "--- GL floor ---"
if [ -f "$HERE/gl-floor-probe.sh" ]; then
    sh "$HERE/gl-floor-probe.sh" > "$OUT/gl-floor.txt" 2>&1 || fail "gl-floor-probe.sh failed"
    grep -E "GL_VERSION|GL_RENDERER|GL device|GL\(compute\)" "$OUT/gl-floor.txt" | head -5
fi

if [ -z "$PY" ]; then
    fail "no python found; install python3 + moderngl + numpy (see docs/cross-vendor-sampling.md)"
else
    for tool in shader_paths diag_compute_paths precision_paths; do
        echo "--- $tool ---"
        if "$PY" "$HERE/$tool.py" > "$OUT/$tool.txt" 2>&1; then
            tail -4 "$OUT/$tool.txt"
        else
            fail "$tool.py failed (see $tool.txt)"
            tail -3 "$OUT/$tool.txt"
        fi
    done

    echo "--- neuroware bench ---"
    MODEL=$(ls "$TREE"/models/*.gguf 2>/dev/null | head -1)
    if [ -n "$MODEL" ]; then
        if "$PY" -m neuroware bench -m "$MODEL" --json --out "$OUT/bench.json" \
               > "$OUT/bench.txt" 2>&1; then
            grep -E "verdict|realistic path" "$OUT/bench.txt" | head -2
        else
            fail "neuroware bench failed (see bench.txt)"
        fi
    else
        fail "no GGUF fixture in models/; skipped neuroware bench"
    fi
fi

echo
echo "done -> $OUT"
[ -s "$OUT/FAILED.txt" ] && { echo "failures:"; cat "$OUT/FAILED.txt"; }
exit 0
