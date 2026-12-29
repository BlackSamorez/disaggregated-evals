#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
umask 077
out=${1:-../../runs/pagoda-mtp2-ctx1}
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
trap 'printf "%s\n" "$?" >"$out/exit-code"' EXIT
.venv/bin/python -u run.py --out "$out" "${@:2}"
