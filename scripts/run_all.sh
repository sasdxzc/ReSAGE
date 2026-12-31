#!/usr/bin/env bash
# Run from any directory. Reuse the checked results by default, or supply a fresh tag.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py="${PYTHON:-python}"
if [[ -z "${PYTHON:-}" && -x "$HOME/anaconda3/envs/tsf/bin/python" ]]; then
    py="$HOME/anaconda3/envs/tsf/bin/python"
fi
tag="${1:-d}"
[[ "$tag" =~ ^[a-zA-Z_][a-zA-Z_0-9]*$ ]] || { echo 'Expected a simple run name' >&2; exit 2; }
"$py" -Bu scripts/queue_gpu.py val "$tag"
if [[ ! -e "outputs/$tag/freeze.json" ]]; then
    "$py" -B utils/audit.py val "$tag" --freeze
fi
"$py" -Bu scripts/queue_gpu.py test "$tag"
"$py" -B utils/audit.py test "$tag"
