#!/bin/sh
# Install the runtime in the checkout. No compiler or training stack required.
set -eu
CDPATH='' cd -P "$(dirname "$0")"

fail() {
    printf 'pi-cw setup failed. %s\n' "$*" >&2
    exit 1
}

check_python() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' ||
        fail "Python 3.11 or newer is required. Check $1. Move any outdated .venv aside, then use a supported interpreter, e.g. PYTHON=python3.12 ./setup.sh."
}

env_python=.venv/bin/python
if [ ! -e .venv ] && [ ! -L .venv ]; then
    python=${PYTHON:-python3}
    command -v "$python" >/dev/null 2>&1 ||
        fail "Cannot find $python. On Debian or Ubuntu, run sudo apt install python3 python3-venv."
    check_python "$python"
    "$python" -c 'import venv, ensurepip' 2>/dev/null ||
        fail "Missing venv or ensurepip for $python. On Debian or Ubuntu, run sudo apt install python3-venv or install the matching versioned venv package."
    "$python" -m venv .venv ||
        fail "Could not create .venv. Check write access, free space and the venv package for $python."
fi

# Never let a broken or unrelated .venv fall back to a system installation.
[ -f .venv/pyvenv.cfg ] && [ -x "$env_python" ] &&
    "$env_python" -c 'import os, sys; sys.exit(sys.prefix == sys.base_prefix or not os.path.samefile(sys.prefix, ".venv"))' ||
    fail "Invalid .venv. Move it aside and rerun ./setup.sh."
check_python "$env_python"
"$env_python" -m pip --version >/dev/null 2>&1 ||
    fail "Missing pip in .venv. Run $env_python -m ensurepip --upgrade and retry."

"$env_python" -m pip --require-virtualenv install --disable-pip-version-check --only-binary=:all: -r requirements.txt ||
    fail "Could not install runtime dependencies. Check the pip output above, network and package index. If no matching wheel is available, use a supported 64-bit Python and Linux distribution."
"$env_python" check_deps.py
printf 'Try the demo with %s live.py wav demo.wav\n' "$env_python"
