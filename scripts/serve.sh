#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
venv_dir=${VENV_PATH:-"$repo_dir/.venv"}
target_model=${LAGUNA_TARGET_MODEL:-poolside/Laguna-S-2.1-NVFP4}
draft_model=${LAGUNA_DRAFT_MODEL:-poolside/Laguna-S-2.1-DFlash-NVFP4}
speculative_tokens=${LAGUNA_SPECULATIVE_TOKENS:-3}
gpu=${LAGUNA_GPU:-0}
host=${LAGUNA_HOST:-127.0.0.1}
port=${LAGUNA_PORT:-8000}
api_key=${LAGUNA_API_KEY:-laguna-local}
max_model_len=${LAGUNA_MAX_MODEL_LEN:-262144}
gpu_memory_utilization=${LAGUNA_GPU_MEMORY_UTILIZATION:-0.90}

usage() {
	cat <<'EOF'
Usage: ./scripts/serve.sh

Serve Laguna-S 2.1 NVFP4 plus its DFlash draft on one GPU.

Common overrides:
  LAGUNA_GPU=0
  LAGUNA_HOST=127.0.0.1
  LAGUNA_PORT=8000
  LAGUNA_API_KEY=laguna-local
  LAGUNA_SPECULATIVE_TOKENS=3  (set to 0 to disable speculation)
  LAGUNA_MAX_MODEL_LEN=262144
  LAGUNA_GPU_MEMORY_UTILIZATION=0.90
  VENV_PATH=./.venv
EOF
}

if [[ ${1:-} == "--help" || ${1:-} == "-h" ]]; then
	usage
	exit 0
fi
if [[ $# -ne 0 ]]; then
	usage >&2
	exit 2
fi

if [[ ! -x "$venv_dir/bin/vllm" ]]; then
	printf 'vLLM is not installed at %s. Run ./scripts/setup.sh first.\n' "$venv_dir" >&2
	exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
	printf 'nvidia-smi is required.\n' >&2
	exit 1
fi
if [[ ! "$speculative_tokens" =~ ^[0-9]+$ ]]; then
	printf 'LAGUNA_SPECULATIVE_TOKENS must be a non-negative integer.\n' >&2
	exit 1
fi

nvidia-smi --id="$gpu"

speculative_args=()
if ((speculative_tokens > 0)); then
	speculative_config=$(printf \
		'{"model":"%s","num_speculative_tokens":%s,"method":"dflash"}' \
		"$draft_model" "$speculative_tokens")
	speculative_args=(--speculative-config "$speculative_config")
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu"
export MAX_JOBS=${MAX_JOBS:-4}

exec "$venv_dir/bin/vllm" serve "$target_model" \
	--trust-remote-code \
	--tensor-parallel-size 1 \
	--max-model-len "$max_model_len" \
	--max-num-seqs 1 \
	--gpu-memory-utilization "$gpu_memory_utilization" \
	"${speculative_args[@]}" \
	--enable-auto-tool-choice \
	--tool-call-parser poolside_v1 \
	--reasoning-parser poolside_v1 \
	--served-model-name laguna \
	--default-chat-template-kwargs '{"enable_thinking":true}' \
	--override-generation-config '{"temperature":0.7,"top_p":0.95}' \
	--api-key "$api_key" \
	--host "$host" \
	--port "$port"
