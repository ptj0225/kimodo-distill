#!/usr/bin/env bash
# Portable environment setup for kimodo-distill
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
export RUNS_DIR="${RUNS_DIR:-$PROJECT_ROOT/runs}"
export STUDENT_CACHE_DIR="${STUDENT_CACHE_DIR:-$PROJECT_ROOT/cache/models}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PROJECT_ROOT/cache/hf_datasets}"
export PYTHONPATH="$PROJECT_ROOT/distill:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
