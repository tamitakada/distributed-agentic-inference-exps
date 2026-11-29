#!/usr/bin/env bash
# Build the vLLM image (once). Rootless; uses Apptainer's default cache (~/.apptainer).
set -euo pipefail
cd "$(dirname "$0")/.."
apptainer build vllm-openai_v0.27.1.sif docker://vllm/vllm-openai:v0.27.1
