# Benchmark data

- `context.ids`: the prompt corpus, 261,760 space-separated token IDs (Qwen3.8 Flash-Next tokenizer,
  no special tokens, no chat template). It is the corpus of NInfer 6000's Flash-Next benchmark
  (SHA-256 of the IDs `e99ca11f…3f85`), so both engines are measured on identical prompts;
  `quench6k bench --ctx N` uses its first N tokens. The text is tiled, so long prompts repeat it and
  MTP acceptance on it is high.
- `results.jsonl`: quench6k measurements, written by `quench6k bench --json`.
- `radixark.jsonl`: quench6k on the RadixArk/Qwen3.8-Flash-Next-NVFP4 checkpoint (not in the chart).
- `ninfer-6000.jsonl`: NInfer 6000 measurements on the same machine (8-bit variant, BF16 KV, 600 W).
- `flint.jsonl`: quench6k on Recursive Flint (vendor NVFP4 GGUF), written by `quench6k flint bench
  --json`, 600 W. The corpus is the text of `context.ids` tokenized with Flint's tokenizer (280,513
  tokens); `copied` counts greedy tokens equal to the corpus continuation (the text is tiled, so it is
  128 of 128 once the prompt has repeated).
- `inkling.jsonl`: quench6k on Inkling 2 Mini, written by `quench6k inkling bench --json` (`mode`
  `plain` or `dspark`), 600 W; the corpus is the text of `context.ids` tokenized with Inkling's
  tokenizer (323,064 tokens). `gpu` was sampled with nvidia-smi during the run (same fields as below).
- `nemotron.jsonl`: quench6k on Munin 2.0 (Nemotron 3 Super's architecture; `model` is the checkpoint
  directory's name), written by `quench6k nemotron bench --json`, 600 W, BF16 caches; the corpus is the
  text of `context.ids` tokenized with Nemotron's tokenizer (330,969 tokens). One record per context,
  sequence count and draft count: `seqs` sequences (corpus windows 37 tokens apart, each a prompt of
  `ctx` tokens) decoded in batched steps, `decode_tok_s` summed over them; `mode` `plain` (`drafts` 0)
  or `mtp` (that many MTP drafts per step), `tokens_per_step` the generated tokens per step of one
  sequence, `copied` as for Flint (first sequence), `gpu` from NVML (fields below).
- `flint-llamacpp.jsonl`: llama.cpp (c7fc50941, `llama-bench -fa 1 -ub 2048`, F16 KV) on the same
  file and machine: `pp<ctx>` for prefill and `tg128 @ d<ctx>` for decode.
- `kbench.jsonl`: the experiment ledger, one record per kernel configuration measured by `quench6k
  kbench --log` (fields in [dev/KBENCH.md](../dev/KBENCH.md) "Experiment ledger"). Numbers and
  settings only: prompts from real conversations (`quench6k context-ids`) never go in this directory.
- `mistral5-d4k.ids` contains 4,077 comma-separated Nano token IDs for the synthetic harbour
  archive prompt. `mistral5.jsonl` stores decode rates as arrays of individual measurements,
  in tokens per second. The chart and table use the median. For batches, `ctx` and `generate`
  are arrays of per-request lengths, and the rate is the aggregate. `generate` includes the
  first token produced during prefill. The reported rate excludes that token. `drafts` is a
  limit. With `adaptive` enabled, verification can use fewer drafts than the head proposed.
  `stop_conf` sets the threshold for proposing another draft. The `revision` field identifies
  the measured engine build.
- `mistral5.svg` and the Nano table use only `mistral5.jsonl`. See the [Nano results](../BENCHMARK.md#mistral-5-nano).
- `results.svg`: rendered from the two Flash-Next files by `crates/benchplot` (see [DEVELOPMENT.md](../DEVELOPMENT.md)).

The Flash-Next files use one JSON object per line.

| Field | |
|---|---|
| `engine` | `quench6k` or `ninfer` |
| `date` | UTC date of the run |
| `mode` | `plain` or `mtp` |
| `drafts`, `adaptive` | MTP draft length, and whether each round picks 1..drafts |
| `sampled` | Sampled with the server's defaults instead of greedy (absent: greedy) |
| `kv` | `bf16` or `fp8` |
| `ctx` | Prompt length in tokens |
| `generate` | Tokens generated for the decode measurement |
| `prefill_tok_s`, `decode_tok_s` | Throughput |
| `tokens_per_round` | MTP tokens per draft-and-verify round |
| `gpu` | GPU during the measurement (NVML, every 200 ms): `temp_max_c`, `sm_mhz_min`, `sm_mhz_mean`, `power_w_mean`, `power_limit_w` (enforced limit; from 2026-10-27), `clock_events` (`power_cap` is normal under load; `sw_thermal`, `hw_thermal`, `hw_slowdown`, `hw_power_brake` set `slowed`) |

Later records replace earlier ones with the same engine, mode, drafts, adaptive and sampled flags, KV
format and context.
