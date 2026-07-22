Home: Anvil-primary - canonical at anvil:/home/infatoshi/kernels/laguna-s-vllm. Run GPU work there via `ssh anvil`; the Mac is a client only.

# Commands and constraints

- Setup and validate with `./scripts/setup.sh` and `./scripts/setup.sh --check`.
- Serve with `./scripts/serve.sh`. The default is concurrency one, DFlash K=3, 262,144 context, and vLLM 0.25.1.
- Before any speculative-decoding measurement, follow [BENCHMARK.md](BENCHMARK.md). Its isolation and equal-work rules are mandatory.
- Before GPU work, run `nvidia-smi`. Never benchmark with another GPU process present.
- Validate shell changes with `shfmt`, `bash -n`, and `shellcheck`, in that order.
- Never put the Laguna gateway in shared Claude Code settings. Use `scripts/claude-laguna` for a process-scoped endpoint.
