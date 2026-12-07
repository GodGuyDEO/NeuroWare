#!/bin/sh
# Repair a copied NeuroWare reference venv so it runs from a new location.
#
#   sh tools/venv-reference.sh <venv-dir> [base-python]
#
# A venv records the *absolute* path of the interpreter it was built with, in
# three places: pyvenv.cfg, the bin/python3 symlink, and the shebang of every
# script in bin/. Copying one verbatim therefore breaks on any other machine.
# This rewrites all three.
#
# The compiled extensions (numpy, moderngl, pyopencl, ...) are CPython 3.13 /
# x86-64, so the target must provide a python3.13. Pass its path as the second
# argument if it is not the python3.13 found on PATH.
#
# Safe to run repeatedly.

set -e

V="$1"
PY="${2:-$(command -v python3.13 || command -v python3 || true)}"

if [ -z "$V" ] || [ ! -d "$V" ]; then
    echo "usage: $0 <venv-dir> [base-python]" >&2
    exit 2
fi
if [ -z "$PY" ]; then
    echo "no python3 found; pass its path as the second argument" >&2
    exit 3
fi

PY_REAL=$(readlink -f "$PY")
if [ ! -x "$PY_REAL" ]; then
    echo "not an executable: $PY_REAL" >&2
    exit 4
fi

# 1. interpreter symlinks. exFAT cannot hold symlinks at all, so a copy made on
#    the stick is missing these; recreate them (and lib64 -> lib) here.
ln -sfn lib "$V/lib64"
ln -sfn "$PY_REAL" "$V/bin/python3"
ln -sfn "$PY_REAL" "$V/bin/python3.13"
ln -sfn python3 "$V/bin/python"

# 2. shebangs in bin/ (activate scripts and Activate.ps1 are left alone)
for f in "$V"/bin/*; do
    [ -f "$f" ] || continue
    if [ "$(head -c 2 "$f")" = "#!" ] && head -1 "$f" | grep -q python; then
        sed -i "1s|^#!.*python.*|#!$V/bin/python3|" "$f"
    fi
done

# 3. pyvenv.cfg
VER=$("$PY_REAL" -c 'import sys; print(sys.version.split()[0])')
BASE=$(dirname "$PY_REAL")
cat > "$V/pyvenv.cfg" <<EOF
home = $BASE
include-system-site-packages = false
version = $VER
executable = $PY_REAL
EOF

# 4. prove it works
"$V/bin/python3" -c 'import sys; print("venv ok:", sys.version.split()[0], "at", sys.prefix)'

echo
echo "repaired: $V"
echo "use it:   $V/bin/python -m unittest discover -s tests"
