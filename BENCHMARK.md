# Speculative-decoding benchmark

This is the reproducible concurrency-one comparison for Laguna-S 2.1 NVFP4 on
one GPU. The primary comparison is no speculation versus DFlash K=3 with the
same target model, prompts, generated length, sampling, server settings, and
GPU state.

## Integrity requirements

- Use an otherwise idle GPU. Run `nvidia-smi` before every server start and use
  a machine-level GPU lock on a shared host.
- Compare one server at a time. The target and draft do not leave enough useful
  headroom for a co-tenant benchmark on the tested 96 GB GPU.
- Keep the prompt JSONL, prompt order, output length, temperature, top-p, seed,
  concurrency, and number of warmups identical between variants.
- Restart the server between variants. This resets cumulative Prometheus
  counters and avoids carrying CUDA graph or prefix-cache state across the A/B.
- Run at least three measured repetitions per variant. Bracket the candidate
  with another baseline run when practical so thermal or system drift is
  visible.
- Report both output tokens/s and draft acceptance. Throughput without
  acceptance cannot explain speculative-decoding performance.

## Prepare representative prompts

Create `benchmark-prompts.jsonl` with one text prompt per line. Use real prompts
from your coding workload rather than benchmark questions likely to resemble
the draft model's training data. Do not publish private traces without
redacting them.

```json
{"prompt":"Implement the requested change in this repository, run the relevant tests, and explain the result."}
{"prompt":"Diagnose the performance regression from the supplied profile and identify the next experiment."}
```

Use at least six prompts. The command below forces 1,024 generated tokens for
every request, so the compared variants perform the same amount of output work.
If your interactive workload normally stops earlier, run a second comparison
without `--ignore-eos` and report it separately.

## Variant A: no speculation

Start the baseline server:

```bash
LAGUNA_SPECULATIVE_TOKENS=0 ./scripts/serve.sh 2>&1 | tee baseline-server.log
```

In another shell, run the fixed-concurrency workload:

```bash
mkdir -p results
OPENAI_API_KEY=laguna-local ./.venv/bin/vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model poolside/Laguna-S-2.1-NVFP4 \
  --served-model-name laguna \
  --tokenizer poolside/Laguna-S-2.1-NVFP4 \
  --trust-remote-code \
  --dataset-name custom \
  --dataset-path benchmark-prompts.jsonl \
  --disable-shuffle \
  --custom-output-len 1024 \
  --num-prompts 6 \
  --num-warmups 2 \
  --request-rate inf \
  --max-concurrency 1 \
  --temperature 0.7 \
  --top-p 0.95 \
  --seed 1234 \
  --ignore-eos \
  --save-result \
  --result-dir results \
  --result-filename baseline.json
```

Save the server metrics, then stop the server with Ctrl-C:

```bash
curl -fsS http://127.0.0.1:8000/metrics \
  -H 'Authorization: Bearer laguna-local' \
  > results/baseline.metrics
```

## Variant B: DFlash K=3

Start a fresh server with the retained speculative configuration:

```bash
LAGUNA_SPECULATIVE_TOKENS=3 ./scripts/serve.sh 2>&1 | tee dflash-k3-server.log
```

Rerun the exact benchmark command, changing only the output filename:

```bash
OPENAI_API_KEY=laguna-local ./.venv/bin/vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model poolside/Laguna-S-2.1-NVFP4 \
  --served-model-name laguna \
  --tokenizer poolside/Laguna-S-2.1-NVFP4 \
  --trust-remote-code \
  --dataset-name custom \
  --dataset-path benchmark-prompts.jsonl \
  --disable-shuffle \
  --custom-output-len 1024 \
  --num-prompts 6 \
  --num-warmups 2 \
  --request-rate inf \
  --max-concurrency 1 \
  --temperature 0.7 \
  --top-p 0.95 \
  --seed 1234 \
  --ignore-eos \
  --save-result \
  --result-dir results \
  --result-filename dflash-k3.json

curl -fsS http://127.0.0.1:8000/metrics \
  -H 'Authorization: Bearer laguna-local' \
  > results/dflash-k3.metrics
```

## Acceptance metrics

vLLM 0.25.1 exports cumulative speculative counters. Because the server was
restarted before the variant, calculate acceptance directly from the saved
metrics:

```bash
metrics=results/dflash-k3.metrics
drafts=$(awk '/^vllm:spec_decode_num_drafts_total{/ {print $2}' "$metrics")
drafted=$(awk '/^vllm:spec_decode_num_draft_tokens_total{/ {print $2}' "$metrics")
accepted=$(awk '/^vllm:spec_decode_num_accepted_tokens_total{/ {print $2}' "$metrics")
awk -v drafts="$drafts" -v drafted="$drafted" -v accepted="$accepted" 'BEGIN {
  printf "draft acceptance: %.4f\n", accepted / drafted
  printf "mean accepted length: %.4f\n", 1 + accepted / drafts
}'
```

`draft acceptance` is accepted draft tokens divided by proposed draft tokens.
`mean accepted length` adds the target token produced by each engine step, which
matches vLLM's logged definition.

## Report

For every variant and repetition, retain:

- The result JSON from `vllm bench serve`, especially output tokens/s, request
  throughput, TTFT, and TPOT.
- The saved `/metrics` response and server log.
- GPU model, driver, vLLM, PyTorch, FlashInfer, speculative-token count, prompt
  count, input-token distribution, and fixed output length.
- Any failed requests or asymmetry. A run with different work or GPU contention
  is invalid rather than merely noisy.

Historical measurements in this repository's README were obtained from a
separate controlled suite. Do not combine those rows with a new run; compare
only results produced by the same benchmark invocation and environment.
