#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
venv_dir=${VENV_PATH:-"$repo_dir/.venv"}
patch_file="$repo_dir/patches/vllm-0.25.1-single-request-gpu-metadata.patch"

usage() {
	cat <<'EOF'
Usage: ./scripts/setup.sh [--check]

Create a Python 3.12 environment, install the pinned CUDA 13 vLLM and
FlashInfer packages, and apply the concurrency-one FlashInfer patch.

Options:
  --check    Validate an existing environment without changing it

Environment:
  VENV_PATH  Environment location (default: ./.venv)
EOF
}

mode=install
case ${1:-} in
"--help" | "-h")
	usage
	exit 0
	;;
"--check")
	mode=check
	shift
	;;
"") ;;
*)
	usage >&2
	exit 2
	;;
esac
[[ $# -eq 0 ]] || {
	usage >&2
	exit 2
}

required_commands=(patch)
if [[ "$mode" == "install" ]]; then
	required_commands+=(uv)
fi
for required_command in "${required_commands[@]}"; do
	if ! command -v "$required_command" >/dev/null 2>&1; then
		printf 'Missing required command: %s\n' "$required_command" >&2
		exit 1
	fi
done

if [[ "$mode" == "install" ]]; then
	uv venv "$venv_dir" --python 3.12 --seed
	uv pip install \
		--python "$venv_dir/bin/python" \
		--torch-backend=cu130 \
		"vllm==0.25.1"

	uv pip install \
		--python "$venv_dir/bin/python" \
		--extra-index-url https://flashinfer.ai/whl/nightly/ \
		"flashinfer-python==0.6.15.dev20260712" \
		"flashinfer-cubin==0.6.15.dev20260712" \
		"flashinfer-jit-cache==0.6.15.dev20260712"
fi

if [[ ! -x "$venv_dir/bin/python" ]]; then
	printf 'Python environment not found at %s. Run ./scripts/setup.sh first.\n' "$venv_dir" >&2
	exit 1
fi

installed_version=$("$venv_dir/bin/python" -c 'from importlib.metadata import version; print(version("vllm"))')
if [[ "$installed_version" != "0.25.1" ]]; then
	printf 'Refusing to patch vLLM %s; expected 0.25.1.\n' "$installed_version" >&2
	exit 1
fi

python_include=$("$venv_dir/bin/python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [[ ! -f "$python_include/Python.h" ]]; then
	printf 'Python.h is missing from %s. Install the Python 3.12 development headers.\n' "$python_include" >&2
	exit 1
fi

site_packages=$("$venv_dir/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
if [[ "$mode" == "check" ]]; then
	if ! patch --batch --reverse --dry-run -d "$site_packages" -p1 <"$patch_file" >/dev/null 2>&1; then
		printf 'The vLLM 0.25.1 FlashInfer patch is not applied cleanly.\n' >&2
		exit 1
	fi
	printf 'The vLLM 0.25.1 FlashInfer patch is applied.\n'
elif patch --batch --forward --dry-run -d "$site_packages" -p1 <"$patch_file" >/dev/null 2>&1; then
	patch --batch --forward -d "$site_packages" -p1 <"$patch_file"
elif patch --batch --reverse --dry-run -d "$site_packages" -p1 <"$patch_file" >/dev/null 2>&1; then
	printf 'The vLLM 0.25.1 FlashInfer patch is already applied.\n'
else
	printf 'The patch does not match the installed vLLM 0.25.1 source.\n' >&2
	exit 1
fi

patched_file="$site_packages/vllm/v1/attention/backends/flashinfer.py"
"$venv_dir/bin/python" -m py_compile "$patched_file"

"$venv_dir/bin/python" - <<'PY'
from importlib.metadata import version

for package in ("vllm", "torch", "flashinfer-python"):
    print(f"{package}=={version(package)}")
PY

if [[ "$mode" == "install" ]]; then
	printf 'Setup complete. Start the server with ./scripts/serve.sh\n'
else
	printf 'Environment check passed.\n'
fi
