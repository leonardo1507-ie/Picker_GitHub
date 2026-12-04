#!/bin/bash
set -e
cd "$(dirname "$0")"
APP_PYTHON=""
for candidate in python3.12 python3.13 python3 "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"; do
    if "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)))' 2>/dev/null; then
        APP_PYTHON="$candidate"
        break
    fi
done
if [[ -z "$APP_PYTHON" ]]; then
    printf 'Install Python 3.12 or 3.13 from python.org, then reopen this launcher.\n'
    exit 1
fi
if [[ ! -x .picker-app-env/bin/python ]]; then
    "$APP_PYTHON" -m venv .picker-app-env
fi
.picker-app-env/bin/python -m pip install --quiet -r requirements-app.txt
exec .picker-app-env/bin/python serve_app.py --browser-key "$@"
