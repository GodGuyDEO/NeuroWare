#!/bin/sh
# gl-floor-probe.sh — the one question the GTX 675MX target cannot answer from
# a spec sheet: does it expose OpenGL >= 4.3, i.e. compute shaders?
#
# NeuroWare's GL device (core/engine.cpp) hard-requires GL 4.3: #version 430
# compute shaders, std430 SSBOs, glDispatchCompute. Below that it refuses to
# start with "GL x.y has no compute shaders". core/ has no texture fallback, so
# 4.3 is the real floor — not the GL 3.3 that docs/target-gtx675mx.md assumes.
#
# Everything here is read-only. It never modifies the tree or the machine.
# Run it wherever the target card is the display GPU:
#
#     sh tools/gl-floor-probe.sh
#
# Verdict line is the last line. Paste that back.

set -u

say() { printf '%s\n' "$*"; }

say "=== NeuroWare GL-floor probe ==="
say "host        : $(hostname 2>/dev/null)"
say "date        : $(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null)"
say "os          : $(uname -s -r -m 2>/dev/null)"

if [ -r /proc/cpuinfo ]; then
    say "cpu         : $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')"
fi
if [ -r /proc/meminfo ]; then
    say "ram         : $(awk '/MemTotal/{printf "%.1f GB\n", $2/1048576}' /proc/meminfo)"
fi

say ""
say "--- GL strings ---"

# Prefer the carried environment: it has moderngl and does not need a display.
# Fall back to a local .venv, then any python3.
PY=""
for c in .venv-reference/bin/python .venv/bin/python python3 python; do
    if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done

if [ -n "$PY" ]; then
    "$PY" - <<'EOF' 2>/dev/null || true
try:
    import moderngl
except Exception:
    raise SystemExit(0)
for req in (460, 450, 430, 330):
    try:
        ctx = moderngl.create_standalone_context(require=req)
    except Exception:
        continue
    i = ctx.info
    print(f"GL_VERSION   : {i.get('GL_VERSION')}")
    print(f"GL_RENDERER  : {i.get('GL_RENDERER')}")
    print(f"GL_VENDOR    : {i.get('GL_VENDOR')}")
    print(f"context      : requested >= {req}")
    print(f"max_texture  : {i.get('GL_MAX_TEXTURE_SIZE')}")
    break
EOF
fi

if command -v glxinfo >/dev/null 2>&1; then
    say "glxinfo     : $(glxinfo 2>/dev/null | grep -m1 'OpenGL version string' | cut -d: -f2- | sed 's/^ *//')"
    say "glxrenderer  : $(glxinfo 2>/dev/null | grep -m1 'OpenGL renderer string' | cut -d: -f2- | sed 's/^ *//')"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    say "nvidia-smi  : $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
fi

say ""
say "--- engine GL device ---"

BIN=/tmp/nw-test-core.$$
if command -v g++ >/dev/null 2>&1; then
    if g++ -std=c++17 -O2 -I core core/engine.cpp core/test_core.cpp -o "$BIN" -ldl 2>/tmp/nw-build.err; then
        "$BIN" 2>&1 | grep -E "GL device|GL\(|devices:" || true
        rm -f "$BIN"
    else
        say "build failed (see below) -- the GL strings above still answer the question"
        head -5 /tmp/nw-build.err 2>/dev/null
    fi
else
    say "no g++ -- skipping the engine build; the GL strings above still answer the question"
fi

say ""
say "--- verdict ---"
say "Read GL_VERSION above. NeuroWare's engine needs >= 4.3 for compute shaders."
say "  >= 4.3  -> the GL compute-shader path should start"
say "  <  4.3  -> the engine refuses; the texture path (GL 3.3) would be required,"
say "             and it is only prototyped in neuroware/bench.py, not in core/"
say "Paste the GL_VERSION / GL_RENDERER lines and the 'GL device' line back."
