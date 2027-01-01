# quench6k documentation

## Commands

| Command | Purpose |
|---|---|
| `quench6k serve` | HTTP server (OpenAI and Anthropic APIs) |
| `quench6k serve-models` | One HTTP endpoint for several models, each loaded when a request names it ([Several models](#several-models)) |
| `quench6k chat` | One chat turn from the command line, streamed to stdout (`--image`, `--video`, `--think`, `--temperature`) |
| `quench6k bench` | Prefill and decode throughput at given context lengths ([BENCHMARK.md](BENCHMARK.md)) |

Development commands (`score`, `gate`, `generate`, `spec-check`, `batch-check`, `vision-check`,
`kbench`, `mtp-probe`, `load`) are described in [DEVELOPMENT.md](DEVELOPMENT.md). Every command
prints its options with `--help`.

## Checkpoints

ModelOpt NVFP4 exports of Qwen3.8 Flash-Next with NVFP4 routed experts in the 48 text layers. The other
projections may be BF16 (quantized to 8 bits at load) or MXFP8 (E4M3 with a UE8M0 scale per 32, used as
stored); NVFP4 block scales may be plain or in ModelOpt's lossless CSF form (decoded at load); the PLE
n-gram table may be BF16, FP8 E4M3 with a scale (Qwen's FP8 table) or NVFP4; MTP experts may be BF16
(quantized to NVFP4 at load) or NVFP4.

| Checkpoint | |
|---|---|
| [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | NVIDIA's quantization-aware distilled checkpoint for one GPU: MXFP8 attention, GDN and shared experts, NVFP4 PLE table (96 GB) |
| [ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | The correctness gate's reference model (a finetune) |
| [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | Qwen's model; FP8 PLE table |

The gate's reference distributions (`oracle/fixtures`) were produced with Swift's weights; they do not
judge other checkpoints, whose numerics differ by design.

Not supported: NVFP4 shared experts or FP8 block-scaled MTP experts (e.g.
[nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD)),
compressed-tensors exports, GGUF.

### Qwen4-35B-A3B

Qwen4-35B-A3B (`qwen4_moe`) is Flash-Next's architecture at a smaller size: 40 layers of hidden size
2048, 256 routed experts of width 512 with 8 per token plus a shared expert of 512, 16 query heads (2
key/value heads of 256), 32 GDN value heads (two per key head), HyperConnection rank 256, a PLE table
of 128-wide rows, one MTP layer. The same engine runs it: `--model` detects it from config.json
(`model_type`), and the Qwen kernels exist for both sizes.

| Checkpoint | |
|---|---|
| [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | ModelOpt NVFP4 routed experts, BF16 elsewhere, BF16 MTP experts (quantized to NVFP4 at load), FP8 PLE table (44 GB) |

Its BF16 projections stay BF16 (`--precision` defaults to the model's profile): quantized to 8 bits as
for Flash-Next they fail the correctness gate (the gate's references and fixtures are described in
[DEVELOPMENT.md](DEVELOPMENT.md#correctness)). About 22 GiB go to the GPU; the PLE table (20 GB) stays
in host memory, memory-mapped. One sequence's attention caches take 22.5 KiB per position in BF16 (10
attention layers and the MTP layer), so `serve` serves the model's full 1,048,576 positions.

Qwen4 ships its chat encoding as Python code (`encoding_qwen4.py`, a tiktoken tokenizer); the server
renders conversations with the checkpoint's compatibility template and tokenizer
(`tokenizer-compat/`), which give the same text and vocabulary. Unlike Qwen's encoder, the flat
rendering lets message text that spells a control token become that token (as with Flash-Next). The
template takes `reasoning_effort` xhigh, high (the default with thinking on), low or off; other efforts
map to the nearest (none and minimal to off, medium to high, max to xhigh), and `enable_thinking: false`
is off. Tool calls use Flash-Next's format, tool results the `tool` role.

Steering packs, rank-1 adapters and the DFlash drafter are made for Flash-Next's weights and are
refused for this model; projection adapters such as OpenUncensored's
[Qwen4-35B-A3B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA)
are served alongside it ([Adapters](#adapters)); vision (the same tower with a 2048-wide merger output),
edits, capture and stored contexts work as for Flash-Next.

### Hy4-flash

Tencent's Hy4-flash (`hy_v4_flash`: 42 layers of gated MLA attention, sliding-window or indexer-selected,
512 latent experts per layer, hashed n-gram "Engram" memory) runs from an NVFP4 export with routed experts
stacked per layer and attention projections BF16 or FP8 with a scale per 128 x 128 block:

| Checkpoint | |
|---|---|
| [Avifenesh/Hy4-flash-NVFP4](https://huggingface.co/Avifenesh/Hy4-flash-NVFP4) | NVFP4 experts with a scale per expert, FP8 attention, FP8 Engram tables with a scale per row (161 GB) |

`quench6k serve --model DIR` detects the model and serves up to `--slots` requests at once (see
[Slots for Inkling 2, Hy4-flash, Flint, Nemotron-H and Mistral 5](#slots-for-inkling-2-hy4-flash-flint-nemotron-h-and-mistral-5); prefix reuse,
drafted decoding, tool calls, reasoning efforts `none`/`high`/`max`); steering, adapters, vision,
edits and stored contexts are not available for it. About 87 GiB of weights load onto the GPU; the
shared experts, the latent projections around the routed experts and the LM head are quantized to FP8 at
load (`QUENCH6K_HY4_FP8`). The four Engram tables (63 GB) stay on the host, memory-mapped; 64 random
rows per token are gathered from them, so keep them in the page cache (`QUENCH6K_HY4_ENGRAM_PRELOAD=1`
reads them in at load) and on uncompressed storage, as for the PLE table below. The vision tower is not
supported yet.

The checkpoint's DFly2 drafter (5 layers) drafts five tokens after each step in one pass: the accepted
token and four mask tokens attend through the target's caches of layers 25 to 41 (and the key lists
their indexers chose), then a hidden correction picks the drafts in order through the target's LM head.
Each step verifies as many of them as are expected to pay off, from running estimates of each draft
position's acceptance and of step times by width (`QUENCH6K_HY4_DRAFTS=N` fixes the count in `quench6k
hy4`; requests with `"mtp": false` decode without drafts; `QUENCH6K_HY4_DFLY=0` does not load the
drafter, and prompt-lookup drafts are used instead). Greedy and sampled decoding stay exact: a draft is
kept only when it is the token the target picks.

The hyper-connection lanes (the residual streams) are kept in FP32, where the transformers model keeps
them in BF16: on the gate's fixtures the generated positions' log-probabilities are closer to an FP32
forward that way (mean |dlogp| 5 to 30% lower), at no measurable cost.

Its correctness gate compares teacher-forced distributions against `tools/ref/hy4_ref.py`, an
independent PyTorch implementation run on the same weights in BF16 (reference A; `--fp32 lanes` keeps the
lanes in FP32 as the engine does, `--fp32 moe_sum` the routed experts' sum) and FP32 (B):

```
python3 -I tools/ref/hy4_fixtures.py --model $M --qwen $SWIFT --out out/hy4-fixtures
python3 -I tools/ref/hy4_ref.py --model $M --fixture out/hy4-fixtures/* --out out/hy4-ref --suffix=-bf16
python3 -I tools/ref/hy4_ref.py --model $M --dtype fp32 --fixture out/hy4-fixtures/* --out out/hy4-ref --suffix=-fp32
# copy each <fixture>-bf16/-fp32 pair into its fixture directory as ref-bf16 / ref-fp32, then
quench6k hy4 score --model $M --fixture out/hy4-fixtures/* --out out/hy4-eng
quench6k gate --fixtures out/hy4-fixtures --candidates out/hy4-eng --ref-a ref-bf16 --ref-b ref-fp32
```

`quench6k hy4 generate` and `quench6k hy4 bench` run greedy generation and throughput measurements
(`--dfly`: drafted decoding).

The engine steps up to 8 sequences at once, up to 8 tokens each (a pending token and its drafts), and
drafts for them in one pass; each sequence's results (logits, caches, drafts) are bit-identical to
running it alone. Small steps use only kernels whose arithmetic for a row does not depend on the step's
other rows (GEMVs, per-head GEMVs, routed experts per token-expert pair, attention with a fixed split of
each row's keys), so a token's bits also do not depend on how many drafts are verified with it, and
drafted greedy decoding gives the plain greedy tokens. `quench6k hy4 width-check` compares one-token
steps with wider ones, `quench6k hy4 batch-check` sequences alone and batched (teacher-forced logits and
caches, greedy decoding with drafts) bitwise, and with `--bench-ctx` measures the aggregate decode
throughput of 1, 2, 4 and 8 batched sequences. Kernels find each row's sequence through per-row
descriptors and per-sequence address tables in device memory, so the CUDA graphs of small steps belong
to the workspace and serve any sequences.

A sequence's indexed layers keep 17,664 bytes per position (cache row, token key and pooled key of 12
layers), in address ranges reserved for its capacity (up to the model's 1,048,576 positions) and backed
by memory in 2 MiB pieces as the sequence grows (`State::reserve`, released by `State::trim`); the
sliding layers' rings (2560 positions) and four boundary snapshots take a fixed 159 MB. Sequences share
what the weights (87 GiB) and the workspace (1.85 GiB with 2048-token prefill chunks) leave: about 4.4 GiB
on a 96 GB GPU, some 260K positions for one sequence or 27K each for eight.

Prefill is canonical, so a prompt's results depend only on its tokens, not on what the sequence held
before: prompts are computed in chunks that end at multiples of 2048 positions (`CANON_CHUNK`,
`Hy4Model::prefill`) and at the prompt's end, and `State::rewind` reuses a cached prefix only up to a
multiple of 2048 at most the common prefix and the sequence's canonical frontier (the boundary up to
which every position came from such whole chunks; decode and verification steps, drafts and partial or
unaligned chunks never advance it, writes below it lower it). Everything after that boundary is
recomputed, earlier replies included, so a turn recomputes up to 2047 cached prompt tokens plus the
previous reply. The rings at the boundary are either still live (the rings still hold the 512 positions
before it) or come from a boundary snapshot: each whole chunk copies the 512 ring positions before its
end (17.7 MB), and a sequence keeps the latest and the three lowest such snapshots (the lowest serve
another conversation with the same system prompt); `State::snapshot` does nothing now. `quench6k hy4
canon-check` runs conversations cold (a fresh sequence per turn), warm and across sequences (another
conversation's cache, interleaved and batched with a third sequence) and requires bit-identical logits
and tokens. Prefill chunks of 1024 instead of 2048 tokens would halve the recomputation but prefill 18%
slower (3.2K instead of 3.9K tokens/s at 4K).

### Inkling 2

Thinking Machines' Inkling 2 Mini (`inkling2_loop`: 24 layers of which 6 .. 17 run three times, 128
experts per layer, sliding-window and full attention with a learned relative-position bias instead of
rotary embeddings, causal convolutions on keys, values and both sublayer outputs, and "block attention
residuals" that mix earlier block sums into each sublayer's input) runs from its original release:

| Checkpoint | |
|---|---|
| [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 experts (MXFP8 in the last four layers), BF16 elsewhere, DSpark drafter in `mtp.safetensors` (20 GB) |

`quench6k serve --model DIR` detects the model and serves up to `--slots` requests at once (see
[Slots for Inkling 2, Hy4-flash, Flint, Nemotron-H and Mistral 5](#slots-for-inkling-2-hy4-flash-flint-nemotron-h-and-mistral-5); prefix reuse while
the rings still hold it, drafted decoding, tool calls, reasoning efforts `none` .. `max`); steering,
adapters, vision, edits and stored contexts are not available for it, and the vision tower is not
supported yet. The model's message tokens (`<|message_model|>`, `<|content_thinking|>`,
`<|content_invoke_tool_json|>`, ...) are decoded to the `<think>` and `<tool_call>` text the server parses,
so `reasoning_content` and `tool_calls` work as for the Qwen models. About 18 GiB of weights load onto
the GPU; the LM head is quantized to FP8 at load (`QUENCH6K_INK_FP8`): it does not move the gate's
distributions measurably, while FP8 layer projections move them by about half the BF16 noise floor.

The residual stream and the block sums are kept in FP32, where the transformers model keeps them in
BF16. The looped model amplifies rounding: its BF16 and FP32 references differ by 0.1 to 0.2 nats per
position on average (Qwen and Hy4-flash: under 0.04), and the engine's generated positions are at least
as close to the FP32 reference as the BF16 reference is. With differences that large, a fixture of a
few hundred positions can fail the gate on a single position where the two references themselves
disagree by nats.

The DSpark drafter (3 dense layers and a recurrent "Markov" head) drafts seven tokens after each step:
the accepted token and seven mask tokens attend, bidirectionally within the block, to context keys and
values computed from four target features of every earlier position (the inputs of layer visits 5, 23
and 41 and the final norm's output, mixed per drafter layer); then the Markov head picks the drafts in
order, biasing the LM head's logits of each block row by a state carried from the previous pick (among
each 256-token block's four best tokens by the LM head alone). The head also states each draft's
probability; the draft policy calibrates those online against what verification keeps, verifies the
number of drafts with the most expected tokens per second, and runs the drafter only while drafted steps
beat plain ones (`QUENCH6K_INK_DRAFTS=N` fixes the count in `quench6k inkling`; `QUENCH6K_INK_DRAFT=0`
does not load the drafter). Decoding stays exact.

Sequences share the GPU's memory by length: a sequence's full-attention caches (8 of the 48 layer
visits, and the drafter's one full-attention layer: 36 KiB per position in all) are reserved as virtual
memory for its capacity (up to the model's 1,048,576 positions) and mapped in pieces as positions are
used (`State::reserve` / `State::trim`); its rings (the sliding layers' keys and values and the
convolution inputs, 4096 positions each, about 3.1 GiB) are allocated with it.

Prefill is canonical, so a prompt's results depend only on its tokens, not on what the sequence held
before: prompts are computed in chunks that end at multiples of 2048 positions (`CANON_CHUNK`,
`InklingModel::prefill`) and at the prompt's end, and `State::rewind` reuses a cached prefix only up to a
multiple of 2048 at most the common prefix and the sequence's canonical frontier (the boundary up to
which every position came from such whole chunks; decode steps, drafts and partial chunks never advance
it, writes below it lower it). Everything after that boundary is recomputed, earlier replies included,
so a turn recomputes up to 2047 cached prompt tokens plus the previous reply. The rings at a boundary are
either still live (within 3056 positions) or the boundary snapshot each whole chunk takes (the last 1040
positions of the sliding keys and values and the last 4 of the convolution inputs, about 0.17 GiB);
`State::snapshot` does nothing now. Up to 8 sequences decode together
(`InklingModel::forward_batch`, 1 to 16 tokens each, at most 64 rows; `draft_batch` drafts for them
in one pass): every kernel of a small step finds each row's sequence, position, caches and rings in a
small per-step descriptor, so one CUDA graph per row count serves any sequences (each sequence also keeps
its last step's drafter features, so its drafts do not depend on other sequences' steps in between), and
each row's results
do not depend on the step's other rows (skinny tensor-core GEMM over up to 64 rows, the GEMV in launches
of at most 16, per-pair experts, per-row attention splits). A sequence's logits, caches and drafts are
bit-identical alone and batched (`quench6k inkling batch-check` compares them and measures batched
steps). One sequence of 1,042,346 tokens prefilled at 1.7K tokens/s (450 W) and decoded at 34 tokens/s
with 38.9 GiB of caches (256K: 4.6K and 97 tokens/s, 11.9 GiB; 512K: 2.9K and 60 tokens/s, 21.1 GiB).

Its correctness gate compares teacher-forced distributions against `tools/ref/inkling_ref.py`, which
drives the transformers implementation's decoder layers (transformers 5.24 or later) one layer at a time
on the GPU, in BF16 (reference A) and FP32 (B):

```
python3 -I tools/ref/inkling_fixtures.py --model $M --qwen $SWIFT --out out/inkling-fixtures
python3 -I tools/ref/inkling_ref.py --model $M --fixture out/inkling-fixtures/* --out out/inkling-ref --suffix=-bf16
python3 -I tools/ref/inkling_ref.py --model $M --dtype fp32 --fixture out/inkling-fixtures/* --out out/inkling-ref --suffix=-fp32
# copy each <fixture>-bf16/-fp32 pair into its fixture directory as ref-bf16 / ref-fp32, then
quench6k inkling score --model $M --fixture out/inkling-fixtures/* --out out/inkling-eng
quench6k gate --fixtures out/inkling-fixtures --candidates out/inkling-eng --ref-a ref-bf16 --ref-b ref-fp32
```

`quench6k inkling generate` and `quench6k inkling bench` run greedy generation and throughput
measurements (`--draft`: drafted decoding).

### Recursive Flint

Recursive Flint (`FlintForCausalLM`, 40B-A2.5B: 49 layers, 14 of full attention and 35 of 513-token
sliding-window attention, 256 experts per layer) runs from either of the vendor's NVFP4 checkpoints
([README](README.md#recursive-flint)): Flint 1.0 as a GGUF (a directory with one `.gguf` file plus the
tokenizer, template and config files of the BF16 repository) and Flint 1.1 as a ModelOpt NVFP4 safetensors
directory (detected from its `config.json`: `FlintForCausalLM` with a `modelopt` NVFP4
`quantization_config`). The safetensors loader presents each tensor as the GGUF holds it (codes and E4M3
block scales re-ordered into the GGUF's 64-value blocks, experts stacked, BF16 norms widened to F32) and
loads it through the same code, so both formats give the same device weights; the metadata comes from
`config.json` (layer types, RoPE-less layers, leading dense layers, window, context; every setting the
engine hard-codes is checked) and the stop tokens from `generation_config.json`. The embedding stays BF16.
`quench6k flint weights-check --model <safetensors dir> --gguf <file> [--device]` compares a safetensors
checkpoint with a GGUF conversion of it tensor by tensor and, with `--device`, the loaded device weights.
Flint 1.1's safetensors equal ggml-org's lossless GGUF conversion in every tensor but the embedding (which
that GGUF holds as Q8_0), and load into byte-identical device weights.

Flint 1.1 is a chat model first: on plain text its perplexity is far higher than 1.0's (89.3 against 21.6
on the same text, 2048-token chunks; llama.cpp gives 91.1 on ggml-org's GGUF of 1.1), and continuing raw
text such as `def fibonacci(n):` without the chat template degenerates (llama.cpp produces the same
tokens), while chat requests, reasoning and tool calls work as with 1.0. Its NVFP4 weights were trained
with quantization-aware and on-policy distillation.
Each sequence's full-attention caches (28 KiB per position with BF16 KV, 14.4 KiB with FP8) are
reserved for the sequence's capacity (at most the model's 262,144 positions) but backed by device memory
only as positions are reached, so concurrent sequences share the memory by their actual lengths; the
sliding layers keep rings of 8,192 positions (up to 560 MiB per sequence). Prefill is canonical, as for
Hy4-flash above, with chunks of 4096 positions (`CANON_CHUNK`, `FlintModel::prefill`): `FlintState::rewind`
reuses a cached prefix only up to a multiple of 4096 at most the common prefix and the canonical frontier,
so a turn recomputes up to 4095 cached prompt tokens plus the previous reply, and its results depend only on
its tokens (`quench6k flint canon-check`; chunks of 2048 would halve the recomputation but prefill 12%
slower, 17.3K instead of 19.7K tokens/s at 8K). Each whole chunk snapshots the 513 ring positions before
its end (35 MiB); a sequence keeps the latest and the seven lowest. Up to 8 sequences with up to 8 tokens each decode in one
step; every row is computed exactly as a one-token step of its sequence alone, so a sequence's tokens do
not depend on which sequences share its steps or on its draft lengths (speculative greedy output equals
plain greedy output). `quench6k flint generate`, `ppl`, `bench`, `batch-check` and `weights-check` are
described in [DEVELOPMENT.md](DEVELOPMENT.md#recursive-flint).

Keep the PLE n-gram table's files (Swift: 92 GiB of BF16 in `embedding-model-*.safetensors`) on
storage without filesystem compression. The table is memory-mapped and gathered on the host, 16 random
rows per token, and most of it is never in the page cache; on a compressed file (btrfs
`compress=zstd`, for example) every row read decompresses a whole extent (measured: 600 µs per row,
prefill 4.2K instead of 10.7K tokens/s). Check with `filefrag -v FILE | grep -c encoded` (must be 0);
to rewrite a file uncompressed on btrfs, create the copy with `chattr +m` set before writing to it
(`cp --reflink=never`), then replace the original.

### Mistral 5 Nano (preview)

Mistral 5 Nano (the consolidated `NemoChonk-Nano-95B-A7B-Preview` checkpoint: `params.json`,
`consolidated-*.safetensors`, `tekken.json`) has 72 sublayers in 40 blocks of one mixer and at most one FFN:
32 gated DeltaProduct mixers (24 heads, three Householder steps per token), 8 sparse multi-query attention
layers (16 query heads of 256, one key/value head, no positional encoding) whose lightning indexer picks
2048 keys per query, 28 latent MoE FFNs (512 MXFP4 experts in a 768-wide latent space, 10 per token, plus a
shared expert) and 4 dense FFNs. Three residual streams are read and written through learned sigmoid weights.

`quench6k serve --model DIR` serves it in the slot scheduler ([Slots](#slots-for-inkling-2-hy4-flash-flint-nemotron-h-and-mistral-5))
with MTP drafts, tool calls, reasoning and images; an abliteration edit file can be served beside it under a
second name (`--adapter`, [Adapters](#adapters)). `quench6k mistral5 plan --model DIR` checks the tensor
coverage and prints the device memory by part (about 54 GiB of weights, plus 5280 bytes per token of
context); `score` writes teacher-forced distributions (oracle.distributions/1), `generate` decodes greedily
from token ids (`--ids` or a fixture's prompt, `--mtp N` with drafts; decode the output with the tokenizer
outside), `mtp-check` and `batch-check` compare drafted and batched decoding with plain greedy decoding
token for token, and `check-weights` writes the load-time weight conversions for comparison with
`tools/ref/mistral5_ref.py`.

Chat: prompts render as `mistral_common` renders them for this tokenizer (tekken v15), from the request
body as sent (object key order kept, so tool schemas and past tool-call arguments render as Python's
`json` writes them), with each image's `[IMG]` grid. Reasoning efforts map to the model's three: `none`,
`minimal` and `low` to low, `medium` and `high` to high, `xhigh` and `max` to max; thinking turned off
(`enable_thinking: false`, `--no-thinking`) is low, as the model always opens a reasoning block; no
effort is high. The output's `[THINK]` block is the reasoning content and each `[TOOL_CALLS]name[ARGS]{..}`
a tool call (OpenAI `tool_calls` with ids, Anthropic `tool_use`), validated against the tools' schemas.
Images come as `image_url` parts (Anthropic `image` blocks): base64 data URLs (the server fetches
no URLs); they are scaled down to at most 1540 px a side and split into 28 px
cells as `mistral_common` does (PNG decodes to the same pixels; other formats may differ slightly in
decoding), and the vision tower (FP32) encodes each image alone, so an image's embeddings do not depend
on the request's other images; recent images' embeddings are kept for the next turn.

The server prefills in steps of 8192 tokens (`QUENCH6K_M5_CHUNK`): its workspace takes 6.1 GiB, 4 GiB more
than with steps of 2048, for about 10% faster prefill; requests that decode meanwhile wait up to about 0.9 s
for a step (0.5 s with 2048).

The MTP layer drafts up to `QUENCH6K_M5_DRAFTS` tokens per pass (default 2), stopping once the drafts'
stated probabilities multiply to less than `QUENCH6K_M5_STOP_CONF` (default 0.7); `QUENCH6K_M5_MTP=0`
does not load the layer. Verification steps keep each row's GDP states as records and commit the
accepted rows, so drafted output is token-identical to plain greedy output.

For single-request throughput, try `QUENCH6K_M5_DRAFTS=3` together with
`QUENCH6K_M5_STOP_CONF=0.98`. The threshold controls whether the MTP layer proposes another
token. The scheduler separately uses measured step costs and observed acceptance at each
confidence level to decide how many proposals to verify. With three drafts and a separate draft
head it starts at 5.4 ms for a single row and 1 ms per extra row. The [adaptive benchmark](BENCHMARK.md#mistral-5-nano)
uses the same policy with the CLI token picker. The pending token already produces one prediction,
so the slot scheduler now limits proposals to one fewer than the remaining output budget.

In four alternating rounds per prompt, three drafts at 0.98 improved overall greedy throughput
by 3.27% at 600 W compared with the two-draft service settings. This test used prose, think-low,
tool-call, vision-chart and the 4K archive prompt. A separate 450 W test on nine prompts,
including the output budget fix, gained 2.38% overall but lost 2.4% on Danish and 1.6% on
multiturn. The budget fix alone gained 0.21% overall. The two-draft default remains in place.
These are ratios of total decode times at equal output lengths. Both tests used two baseline runs
per round, reversed run order on alternate rounds and checked output IDs and committed state.
The 600 W test used up to 256 tokens for the archive and 104 elsewhere. The 450 W test used up to
104 tokens throughout. During samples above 400 W the median clocks, temperatures and power
were 2767 MHz, 83 °C and 552 W at 600 W and 2520 MHz, 75 °C and 450 W at 450 W.

Drafts come from a draft head of their own: the head's rows for the 65536 most frequent token ids (every
special id, then ids ranked by their frequency in public code, documentation, JSON, English and Danish text
and generated chat text; `tools/mistral5_draft_vocab.py` writes the list), quantized to MXFP8 at load
(about 0.19 GiB). A draft pass then reads about 0.2 GB for the head instead of 1.6 GB; a draft is always one
of those tokens, and its stated probability is the softmax over them. Verification always uses the full
head, so the draft head changes only how many drafts are accepted, never the output. One request alone
decodes 12-19% faster with it than with drafts from the full head (16% on average over nine
fixtures), at about the same acceptance.
`QUENCH6K_M5_DRAFT_HEAD=full` drafts with the full head (no copy), `bf16` keeps the rows BF16;
`QUENCH6K_M5_DRAFT_VOCAB` sets the rows (a multiple of 8192 up to 65536, or `all`).

An experimental draft head added 64 recent distinct IDs outside a static tier, taking rows
from a full MXFP8 copy of the head. At 600 W, with two drafts and a 0.7 threshold, 32,768 static
rows plus those recent IDs improved aggregate decode throughput by 0.60% over the usual
65,536. The 40,960 and 49,152 tiers with recent IDs gained 0.37% and 0.43%. These runs used
code, Danish, think-max, tool-result, vision-receipt, multiturn and the archive prompt, up to 104
output tokens each. The timing includes updates during decode and excludes the initial prompt
scan and row setup. The smallest dynamic head slowed code, vision-receipt and multiturn.
The released engine keeps the static draft head.

Formats and precision: the routed experts stay MXFP4 as stored and run W4A8 (MXFP8 activations with the
scale rounded up, the fc1 output rounded to BF16 before the clamp, as served); the FP8 projections are
quantized at load from their BF16 masters with the checkpoint's scales (exact in BF16) and kept as BF16;
everything else is BF16 as stored. The residual streams, the gated DeltaProduct recurrence and the router
are FP32; the key/value cache and the indexer are FP8 with a power-of-two scale per 128 values, as trained.

The BF16 matrices that decoding reads most, the gated DeltaProduct mixers' input and output projections and
the head, are kept in a lossless 12-bit form, B12 (`kernels/b12.cuh`): per 256 values of a row, a sorted
table of the distinct upper bytes (the sign and the exponent's upper seven bits; at most 16), each value's
lower byte and a 4-bit index into the table, 400 bytes in place of 512. A record with more than 16 distinct
upper bytes keeps its values as BF16 in a side area (2 of about 10.9 million records in this checkpoint).
The matrices are encoded on the GPU at load and every value is decoded and compared with the original; a
matrix that does not decode exactly stays BF16. This saves 1.13 GiB, and a decode step reads 22% less for
those matrices: the skinny GEMM decodes the records as it reads them (steps of up to 32 rows), and longer
steps decode each matrix to BF16 in a 109 MiB workspace buffer before their GEMMs (the head in slices). The
results have the same bits as from the BF16 matrices. `QUENCH6K_M5_B12=0` keeps the matrices BF16.

Steps of up to 64 rows (decode, MTP verification) and longer steps (prefill) use two sets of kernels. Up to
64 rows: projection inputs go to the GEMMs as two BF16 parts, hi + lo (`QUENCH6K_M5_ACT=bf16` rounds them to
BF16 instead; `QUENCH6K_M5_HEAD=bf16` likewise for the head), the experts, the router and the sparse attention
run on FP32 cores. Most projections of these steps (all but the head, the GDP output projection and the
latent expansion, whose shapes suit the tensor cores' skinny GEMM better) run on a narrow GEMV: FP32 FMAs of
the weights' exact values (BF16, MXFP8 or B12) with the inputs' hi + lo sums, each output summed over its lanes
and slices of K in a fixed order, so a row's bits do not depend on the step's other rows. The router logits
run on it too, with FP32 inputs (`QUENCH6K_M5_NV=0`: the skinny GEMM and the separate router for all, with
other rounding).
Longer steps run on the tensor cores: the experts as block-scaled MXFP8 x MXFP4 MMAs, each 32-value block's
product sum added to an FP32 sum in order; the router with its FP32 input split exactly into three BF16 parts
(`QUENCH6K_M5_ROUTER_TC=0`: on FP32 cores); the sparse attention with the FP8 keys and values widened exactly
to BF16 and the queries and softmax weights split exactly into three BF16 parts (`QUENCH6K_M5_ATT_TC=0`: on FP32
cores); the projections with BF16 inputs (one part), which is at least as precise as the reference's MXFP8
inputs to its FP8 projections. The recurrence (each Householder update in turn) is the same in both.
`QUENCH6K_M5_MMA=0` runs long steps with the short steps' kernels. Experimental, for long steps:
`QUENCH6K_M5_GDP_FUSED=1` fuses each token's three recurrence updates (the state enters only through four dot
products); `QUENCH6K_M5_W8A8=1` gives the FP8 projections MXFP8 inputs as the reference does (measurably less
precise). Within each set, results do not depend on how a sequence is split into chunks. A chunk of more than 64
tokens and the same tokens in chunks of at most 64 differ in rounding.

When every query in a step sees at most 2048 keys, attention uses every visible key in position order.
The trunk and MTP layer skip the indexer's query projection in that case. They still cache indexer keys
for later steps. CUDA graphs have a separate bucket ending at 2048 and belong to the sequence whose
cache addresses they captured. Replacing a slot's state requires new captures even if the allocator
reuses an address.

The narrow GEMV for 2–4 rows forms the hi + lo sum once per block when it stages the input in shared
memory. Each consuming warp previously formed the same sum. The router still reads FP32. On an RTX PRO
6000 at 450 W, interleaved graph replays including the full head and argmax gave the following results.
Each arm started from the same prefill. The per-step argmax IDs, final logits and state checksums matched.

| Change | Prompt tokens | Rows per step | Median time before → after | Median speedup (p10–p90) |
|---|---:|---:|---:|---:|
| Skip indexer queries | 43 | 1 | 5.175 → 5.115 ms | 1.16% (1.10–1.18%) |
| Stage hi + lo | 4077 | 2 | 6.267 → 6.230 ms | 0.60% (0.56–0.69%) |
| Stage hi + lo | 4077 | 3 | 7.493 → 7.443 ms | 0.68% (0.63–0.78%) |
| Stage hi + lo | 4077 | 4 | 8.206 → 8.116 ms | 1.07% (0.93–1.14%) |

These are fixed-width steps. MTP acceptance and drafting time also affect generated tokens per second.
The first comparison used eight alternating rounds of 72 steps, the others six rounds of 48 steps.
The median difference between duplicate baseline arms was at most 0.05%. Under load the GPU ran near its
power cap, with median clocks of 2640 and 2662 MHz and temperatures of 66 and 65 °C respectively.
Staging the sum for one row slightly slowed short-context decode, so that path retains per-warp sums.

Repeating the same tests at a 600 W limit gave these results. The median baseline-to-baseline
difference stayed within 0.06%. During active samples above 400 W, median clocks were 2805 and
2790 MHz, temperatures 60 and 68 °C, and board power 490 and 509 W respectively.

| Change | Prompt tokens | Rows per step | Median time before → after | Median speedup (p10–p90) |
|---|---:|---:|---:|---:|
| Skip indexer queries | 43 | 1 | 5.128 → 5.068 ms | 1.18% (1.10–1.23%) |
| Stage hi + lo | 4077 | 2 | 6.174 → 6.152 ms | 0.33% (0.25–0.51%) |
| Stage hi + lo | 4077 | 3 | 7.375 → 7.344 ms | 0.38% (0.25–0.64%) |
| Stage hi + lo | 4077 | 4 | 8.008 → 7.945 ms | 0.77% (0.73–0.80%) |

Decode attention stages consecutive scores in shared memory with a padding word after each group of
32. The two warps compute the prefix maximum of the groups, then each thread computes one group's
corrections and probabilities. For a full group whose scores never exceed the previous finite maximum,
every correction is exactly one. Skipping those multiplications keeps the order of the FP32 weighted
sum. The same code handles the trunk's FP8 cache and the draft layer's BF16 cache.

On the same GPU at 600 W, eight alternating rounds of 72 steps after 4077 prompt tokens gave
5.474 → 5.444 ms for one row (+0.54%, p10–p90 0.46–0.59%) and 7.316 → 7.289 ms for three rows
(+0.39%, 0.30–0.45%). Duplicate baseline medians differed by at most 0.07%. After 43 prompt tokens
the difference was within the noise. Smaller blocks for the GDP input projection (one, two or four
warps against eight) lost throughput at all four tested widths, so it retains eight warps. Median
clocks and temperatures in the two experiments above 400 W were 2812 MHz at 55 °C for attention
and 2790 MHz at 63 °C for the projection.

Steps of up to 32 rows run each MoE block on two streams. The routed experts read only the shortcut read that
the previous block's last residual write made, so their router, experts and output projection start on a side
stream at the block's start, beside the mixer, its residual write and the shared expert, and the block's last
write waits for them. The main path runs on a stream of the device's highest priority (CUDA graphs keep the
priority each kernel was captured with), so the block scheduler starts its blocks first and the routed experts
use what is left; at the default priority the routed experts slowed the mixer about as much as they saved. The
schedule changes no result. Against only the shared expert beside the routed experts (`QUENCH6K_M5_OVERLAP=1`),
a plain decode step takes 5.16 instead of 5.72 ms after a short prompt, 5.52 instead of 6.03 ms at a 4K context
and 5.62 instead of 6.16 ms at 64K (450 W); with two MTP drafts one request decodes 9-10% faster. Before the
narrow GEMV and the 12-bit storage, 8 requests in batched steps were 12% faster without drafts (530 against
475 tok/s) and 3% with them. Reading the weights of the
projections after the mixer's into L2 on a third stream was slower (7.23 ms at 4K with the reads beside the
recurrence, 7.40 ms beside the mixer's projection): those projections are bound by their instruction stream
rather than by memory, and the reads take bandwidth from the routed experts.

For a captured single-row step with routed overlap, a third stream reads the first 16 MiB of
the **next** GDP block's B12 input projection into L2. It starts before the routed experts and
joins at the block boundary. The kernel issues eight independent reads at a time across 32 blocks.
Reading the whole projection cost 14% of throughput at 4K. Starting the 16 MiB read after the
mixer cost 12%. Eager execution, other weight formats and multi-row steps skip this work.

| Power limit | Prompt tokens | Median plain step before → after | Median speedup (p10–p90) |
|---|---:|---:|---:|
| 450 W | 43 | 5.142 → 5.070 ms | 1.44% (1.41–1.45%) |
| 450 W | 4077 | 5.501 → 5.423 ms | 1.45% (1.28–1.55%) |
| 450 W | 63922 | 5.597 → 5.537 ms | 1.04% (0.95–1.15%) |
| 600 W | 43 | 5.080 → 5.005 ms | 1.45% (0.99–1.64%) |
| 600 W | 4077 | 5.440 → 5.350 ms | 1.65% (1.50–1.72%) |

Each round replayed the same prefill with two baseline arms and several prefetch settings,
reversing the order each round. The comparison uses the mean of the two baseline times per round.
At 450 W we ran four rounds of 56 steps, at 600 W six rounds of 72. Median differences between
baseline arms stayed within 0.13%. All token IDs, final logit bits and state checksums matched.
During samples above 400 W, median clocks, temperatures and board power were 2632 MHz, 65 °C
and 450 W at the lower limit and 2805 MHz, 58 °C and 471 W at the higher limit.

For one token, the routed experts' second projection (fc2) now uses one warp per block. Ten
experts with 768 outputs each give 240 blocks of 32 threads, up from 120 blocks of 64 on
a GPU with 188 SMs. Each block stages one input row and three weight chunks, reducing dynamic
shared memory from 68 to 29.5 KiB. Each thread still computes one output in the same FP32
order. The first projection and multi-token calls keep the two-row, four-stage kernel.

| Power limit | Prompt tokens | Median plain step before → after | Median speedup (p10–p90) |
|---|---:|---:|---:|
| 450 W | 43 | 5.068 → 5.060 ms | 0.14% (−0.09–0.19%) |
| 450 W | 4077 | 5.419 → 5.384 ms | 0.62% (0.57–0.71%) |
| 600 W | 43 | 4.995 → 4.991 ms | 0.09% (0.05–0.14%) |
| 600 W | 4077 | 5.355 → 5.328 ms | 0.52% (0.44–0.64%) |

These are six alternating rounds of 64 steps including the full head and argmax. Each round
compares against the mean of two baseline times with the same prefill. The duplicate baselines'
median differences stayed below 0.04%. All generated IDs, final logit bits and state checksums
matched. Above 400 W, median clocks, temperature and power were 2610 MHz, 66 °C and 450 W
at the lower limit and 2805 MHz, 63 °C and 504 W at the higher limit.

The 4K gain held at both power limits. The short-prompt effect was small. Increasing the
prefetch to 20 MiB slowed the short prompt when tested alone. Changing router selection
added no consistent gain over the fc2 change. A specialized B12 input projection that
skipped exception handling on matrices without exceptions lost about 1% at 4K and 600 W.

Draft selection now downloads the token IDs, log-sum-exp values and target logits in one transfer.
The host still computes confidence from the same FP32 values. At 600 W on the 4077-token prompt,
median selection time fell from 45.1 to 34.5 µs. With up to two drafts, throughput improved by
0.28% (p10–p90 of 0.20–0.35%) over ten alternating rounds of 128 output tokens. Draft IDs and
confidence bits, output IDs, final logits and state checksums matched.

`QUENCH6K_M5_GDP_CHUNKED=1` (experimental) runs the recurrence of long steps by chunks of 16 tokens at
absolute positions that are multiples of 16: the gated delta rule's chunked form gives each chunk's starting
state (cumulative log decays in FP64; per chunk, the triangular system solved by forward substitution on the
residual; a chain over the chunks), and each chunk's outputs come from the token-by-token updates from that
state, all chunks at once. Against an FP64 recurrence on real rows of a 24K-token prompt, heads with long
memory (decay near 1 over thousands of tokens) are 5-15x more precise and their error grows more slowly with
position; heads whose state decays within a few tokens are unchanged. The model's distributions do not get
closer to the reference's for it: under the precision gate at chunk 512 the total KL rises from 2.11e-3 to
2.25e-3 (just over the 5% bound) and long-6k misses one top-1 more than its bound allows. It costs about 1.5x
the token-by-token scan's time (6.2 against 4.1 ms per layer and 8192 tokens; prefill 13% slower at 8K, 9%
at 256K) and a workspace of about 64 KB per token of a step. Results do not depend on a split at a position
that is a multiple of 16; elsewhere a split changes rounding.

`tools/ref/mistral5_gate.py` checks an engine's distributions against the reference's precise mode and the
vLLM fork the model was published with. `--policy ref` bounds each fixture by the fork's own distance to the
precise mode (with slack for the noise of short fixtures) and, with `--base`, the position-weighted totals over
all fixtures by a fixed base build's (KL within 5%, top-1 misses within two standard deviations of a count, mean
NLL difference); the default policy
also bounds the distance to the fork by the fork's run-to-run spread.
The gate requires matching position counts, prompt lengths and top-k widths. It validates rankings over
the whole file and checks the target logits against the fork's `sequence.json` when present. Only completion
positions contribute to the metrics. `mistral5 score --repeat 2` fails on any changed score bit or ranked
token ID, including the first draft's scores with `--mtp`.

### Muse Glimmer 1.5 (text, in development)

Meta's Muse Glimmer 1.5 30B (`MuseGlimmerForConditionalGeneration`) loads from the ModelOpt MIXED_PRECISION
NVFP4 package (`Muse-Glimmer-1.5-30B-NVFP4`): the text model with image input
([below](#muse-glimmer-15-images)) and its chat format in the server, with an abliteration edit file as a second
model name ([Adapters](#adapters)); no video or drafter yet. The text model: 52 blocks with sandwich norms (gain 1 + w; the two post-norms with eps 1e-8), 32
query and 2 key/value heads of 128 with weightless per-head q/k norms (queries times 3.87) and a sigmoid output
gate, NeoX RoPE (base 5e5) and a 2048-position sliding window on 39 layers and full causal attention without
positional encoding on the global layers 3, 7, ..., 51, a SwiGLU MLP of 19968, embedding rows normalized
without a gain, and logits 20 tanh(0.196 z / 20).

Every text weight stays as stored, NVFP4 (E2M1 codes, an E4M3 scale per 16 values, an FP32 scale per tensor):
q, k, v and the output gate stacked into one matrix, as are the MLP's gate and up projections (they share
their global scale, which the loader checks). 14.6 GiB on the GPU. The attention projections and the head
take BF16 activations (W4A16). The MLP's activations are chosen by `--mlp` or `QUENCH6K_MUSE_MLP`:

| `--mlp` | MLP activations |
|---|---|
| `static` (default) | NVFP4 with the package's calibrated `input_scale` (block scale = amax x (1/6) / input_scale in E4M3, round to nearest even; as vLLM serves it) |
| `dynamic` | NVFP4 with a scale per token (global scale amax / 2688, the rule of the quantization-aware training) |
| `bf16` | BF16 (W4A16) |

Against an independent FP32 reference of the same weights without activation quantization, over 17 text
fixtures (6,765 teacher-forced completion positions, top-32 KL): `bf16` 2.5e-5 (7 top-1 differences), `static`
1.4e-2 (237), `dynamic` 1.4e-2 (235); vLLM serving the package 1.4e-2 (216).
Residual lanes, norms, the SwiGLU
product and logits are FP32 (vLLM keeps the residual, the embedding and the logits in BF16). Keys and values are
cached in BF16: the sliding layers in rings of window + step positions, the global layers for the whole
sequence (13 KiB per position). Each GEMM output is one FP32 accumulator over the inputs in ascending order and
attention folds its 64-key tiles in fixed groups of 1024 absolute positions, so a row's bits do not depend on the
step size or on the other rows of a step (`crates/cuda/tests/muse.rs`).

The engine (`crates/engine/src/muse/forward.rs`) keeps one `State` per sequence (its position, token history,
sliding-layer rings and the global layers' growable caches) and one `Workspace` per engine. `Model::forward`
runs a step of one sequence (any number of tokens, in prefill chunks of the workspace's size; negative token
ids are image rows filled by the state's `ImageRows` hook); `Model::step` runs 1 to 16 tokens of each of several
sequences as one batch (decode and draft verification). `State::truncate` drops rejected positions, and
`snapshot` / `rewind` reuse a prefix after the rings have wrapped (a ring keeps the last window plus 80
positions; snapshots copy the rings, which the server does before a prompt's last chunk and at its end). `quench6k muse batch-check` checks that greedy decoding
alone and batched, verification steps of up to 16 rows with random rejections, the chunked prefill of the same
tokens, and a rewind to a snapshot give the same logits bit for bit; `muse bench` measures prefill and decode.

Kernels by step size, every one with the bits of the others: steps of up to 16 rows take GEMV kernels that run
the tile GEMMs' MMA chains, an attention split over the key groups with an ordered fold, and run as CUDA graphs
with programmatic dependent launch (keyed by row count and the global layers' group count); steps of 1024 rows
or more decode the W4A16 weights to BF16 (exact) and run a BF16 GEMM with the same chain. The residual adds
are fused with the next norm and its quantizer, and the gate/up GEMM computes SwiGLU (and the static quantizer
of the down projection's input) in its epilogue. Switches, each giving the same bits: `QUENCH6K_MUSE_GEMV=0`,
`QUENCH6K_MUSE_DECODE_ATTN=0`, `QUENCH6K_MUSE_GRAPHS=0`, `QUENCH6K_MUSE_DEQUANT=0`, `QUENCH6K_MUSE_GLU=0`,
`QUENCH6K_MUSE_ATT_ROWS=4` (prefill attention rows per CTA); `QUENCH6K_MUSE_PROF=1` times each op of eager
steps (`muse bench --prof`). `QUENCH6K_MUSE_SWA_GROUP=256` folds the sliding layers in groups of 256 positions
(faster decode beyond the window, different bits: it passes the `ref` gate in the 4-bit modes and the `a16`
gate in aggregate, but not on every fixture).

`quench6k muse plan --model DIR [--drafter DIR]` checks every tensor's stored format against the quantization
config (per-layer algorithms, MXFP8 with `weight_scale_inv`) and prints the memory by part; `check-weights`
compares the device weights with the checkpoint byte for byte and the kernels' dequantization with the CPU's
bit for bit (`--bf16 DIR`: the first rows of each matrix against the BF16 release); `generate` decodes
greedily from token ids or a fixture's prompt; `score` writes teacher-forced distributions
(oracle.distributions/1; `--repeat N` checks that repeated runs are bit-identical; `--dump DIR` writes the
residual after each block). `score`, `generate`, `batch-check` and `bench` take `--adapter FILE` (an abliteration
edit file; `batch-check`: the odd sequences adapted, mixed with base ones in the batched steps).

#### Muse Glimmer in the server

`quench6k serve --model DIR` serves the package in the slot scheduler (`crates/cli/src/serve/muse.rs`): each
slot's sequence has its own growable state (global caches mapped as it grows, sliding rings of window + 16 + 64
positions, ring snapshots before the last prefill chunk and at the end of the two latest prompts), so a
conversation's next turn reuses its cached prefix, and so does a retried or edited last turn (all but the
prompt's last chunk); conversations moved out of device memory go to the context store
([Slots](#slots-for-inkling-2-hy4-flash-flint-nemotron-h-and-mistral-5)); the decoding sequences step together (`Model::step`, each sequence's bits as alone) with the drafts of
the DFlash2 drafter given by `--dflash DIR` ([below](#muse-glimmer-speculative-decoding)), else prompt-lookup
drafts. Requests without sampling settings use the checkpoint's generation config (temperature 1, top_p 0.95,
top_k 64).

Images: OpenAI `image_url` parts (and `input_image`, `image`) and Anthropic image blocks, as base64 data URLs
only (the server fetches no URLs); video parts are refused. The template writes one `<|patch|>` per image part,
which expands into the image's run (`<|image_start|>`, one patch token per image row, `<|image_end|>`): for the
four vision fixtures the prompt ids and pixel arrays equal vLLM's bit for bit. The tower encodes each image
alone (rows of recent images are kept by content, up to 512 MiB besides the current request's, since a
conversation sends its images again with every turn), and the prompt's patch tokens take the rows while it is
prefilled; steps with image rows run eagerly, decoding is unchanged, and image and text requests share the
batched steps. A sequence's history keeps the patch tokens and its image keys (content hashes) the images, so a
next turn reuses the cached prefix up to the first image whose content changed. A prompt's image rows are
dropped once it is prefilled, or when its client goes away during the prefill. `--no-vision` loads no tower
(image requests fail); `QUENCH6K_MUSE_VISION_ACT` picks the tower's activations as for the commands.

Prompts are rendered by the checkpoint's own `chat_template.jinja` over the request as sent, keys in their
order (`crates/cli/src/muse_chat.rs`): `{%- generation %}` blocks kept as plain blocks, `strftime_now` for the
"Current date" line, `tojson` as Python's `json.dumps`, and trim/lstrip blocks as transformers renders it.
`reasoning_effort` (or `chat_template_kwargs.reasoning_effort`) is `low`, `medium`, `high` or `xhigh` (the
template's default, "Reasoning strength" 8, 32, 256 and 512); `max` is `xhigh`; `none`, `minimal`, `off` and
thinking turned off (`enable_thinking: false`, Anthropic `thinking.type: disabled`) close an empty `self` message
and let the reply start at the next message. Generation stops at `<|end_of_text|>` and `<|eot|>`; `<|eom|>` ends
one message of a reply.

A reply is a run of messages `assistant to=RECIPIENT<|message|>BODY<|eom|>`: `self` is reasoning, `user` and
`commentary` are content, any other recipient is a tool call whose body is ATEM XML
(`<atem:function_calls><atem:invoke name=...><atem:parameter name=...>value</atem:parameter>...`); consecutive
tool messages are parallel calls. Parameter values are typed by the tool's declared schema: a string parameter
keeps its text, others parse as JSON (an unparsable value stays a string). A recipient `f.f`, or `f.x` when no
tool is named `f.*`, is the tool `f`. Streams hold back a header's text until it is known, so no markup reaches
the client; the server rewinds a malformed call to its header and retries as for other models. Against the
transformers renders (`out/muse/oracle/renders.json`: 40 renders and 3 errors) and vLLM's prompts and parsed
replies for the oracle's chat fixtures, rendering is token-identical and the parsed reasoning, content and tool
calls are equal (`QUENCH6K_TEST_MUSE`, `QUENCH6K_TEST_MUSE_FIXTURES`, `QUENCH6K_TEST_MUSE_ORACLE` and
`QUENCH6K_TEST_MUSE_CHAT` point the tests at them).

#### Muse Glimmer speculative decoding

`--dflash DIR` with Meta's DFlash2 drafter (`Muse-Glimmer-1.5-30B-NVFP4-assistant`;
`crates/engine/src/muse/dflash.rs`, kernels in `kernels/dflash.cu` shared with Flash-Next's drafter) drafts 15
tokens per pass: five dense layers (D 6656, 32 query / 8 key-value heads, q/k norms with gain, NeoX RoPE theta 5e5)
over the block [anchor, mask x 15], non-causal, attending to a ring of the last 2048 positions' context keys and
values. A position's context is the target's residual after blocks 1, 13, 25, 37 and 49 (the workspace's taps,
FP32, cast to BF16 and concatenated), through `fc` and `hidden_norm`, then each layer's k / v projections, k-norm
and RoPE; it goes into the sequence's rings as the position is committed (prompt chunks, the kept rows of each
verification), so rejected drafts never reach them. Around each sublayer a two-tap dynamic convolution over the
block (coefficients from the normed input, `kernel_projection` + `base_kernel`); the block rows start as the
target's NVFP4 embedding rows (no norm) and end in the target's NVFP4 head (raw logits: no multiplier, no soft
cap); the candidate selector walks one path through each row's top 16 (unary logit plus a rank-256 bilinear term
between the predecessor and the candidate), and states each pick's probability among its 16. Weights as shipped:
the projections NVFP4 W4A16 (GEMV kernels for up to 16 rows), the convolution projections, selector and
codebooks BF16 (a tensor-core GEMV); residual FP32. A drafting round (context rows plus the block, every drafting
sequence batched) runs as one CUDA graph per sequence count (`QUENCH6K_MUSE_DRAFT_GRAPHS=0`: eagerly, the same
bits) and takes about 3.6 ms; the drafter holds 1.74 GiB, its rings 40 MiB per sequence.

Verification is the target's own step (up to 16 rows per sequence, batched), so greedy output with drafts is the
output without them, token for token, and sampled output follows the server's exact-verification rule (a draft
is kept when it is the token the sampler picks at its position). Under an adapter overlay the drafter drafts for
the edited target (its taps). Verification steps take the split decode attention and CUDA graphs like decode
steps; on the global layers, rows of one sequence share key / value tiles once a step's keys pass 48K positions
(`attn_verify`, up to 4 rows per CTA, the same bits as a row per CTA; `QUENCH6K_MUSE_VERIFY_RPC=1|2|4` fixes it):
a 16-row verification at 256K positions takes 31 ms instead of 51.

How many drafts a step verifies: in the server, the draft policy of drafters that state probabilities
(`Drafter::Conf`: the count with the most expected tokens per second, from the stated probabilities as
calibrated on the request's drafts so far and the timed steps; batched steps plan the rows across sequences).
Measured single-sequence at 450 W (`spec-bench`, 256 tokens after 4K and 64K filler, code / prose / Danish / a tool
call): a cutoff on the product of the stated probabilities of 0.1 to 0.3 is the best choice or within 2% of it
everywhere; all 15 drafts are as good on code at 4K but up to 20% slower on prose and Danish, where most drafts
are rejected and a 16-row verification costs 14 ms (4K) to 18 ms (64K) against 12.5 to 13.5 ms for two rows.
Greedy output does not depend on the width. Decode speed with the policy (one sequence, 256 greedy tokens, 600 W;
plain decoding in brackets): code 333 / 509 / 341 / 163 tok/s at a short prompt / 4K / 64K / 256K (87 / 82 / 77 /
58), prose 170 / 152 / 136 / 102, Danish 148 / 135 / 97 / 90, a tool call 301 / 276 / 131 / 171.

`quench6k muse spec-check --model DIR --drafter DIR --fixture F ... [--width 15,p0.3] [--batch] [--adapter FILE]`
decodes each fixture greedily with and without drafts (and with `--batch` all fixtures together; with
`--adapter` the even fixtures adapted and the odd ones base) and requires identical tokens; it prints tokens per
verification and accepted drafts by position beside vLLM's DFlash run of the same prompt (the fixture's
`chat-dflash.json`, whose prompt and completion length it uses). `--width` is a fixed count of drafts or
`p<cutoff>` (drafts while the product of their stated probabilities stays at or above the cutoff) or `policy` (the
server's draft policy, the drafter run every round).
`muse spec-bench --source F ... --filler F --ctx 0,4096,65536` times decoding with and without drafts after
filler tokens; `muse draft-dump` writes the drafter's inputs and outputs at cut points of fixtures for
`tools/ref/muse_dflash_ref.py`, an FP32 reference on the dequantized weights.

### Muse Glimmer 1.5 images

`muse generate` and `muse score` take images with `--image FILE ...` (or the files a fixture's `request.json`
names): the prompt holds one `<|patch|>` per image, which expands to `<|image_start|>`, one `<|patch|>` (token
200092) per image row and `<|image_end|>`; prompts already expanded are checked against the images' grids.
The image rows replace the embedding rows of those tokens; the rest of the text model is unchanged. The
vision module's `ImageRows` is the text engine's image hook: a step's token id -1 - k takes image row k (a
splice after the embedding), and steps with image rows run without CUDA graphs. Video is not
supported yet.

Preprocessing reproduces the reference processor's arrays bit for bit: the image is decoded to 8-bit RGB, its
size rounded to 28-pixel cells (at most 4096 cells, the aspect ratio kept as closely as the cells allow), resized
with an antialiased Lanczos filter (a = 3) in 8-bit fixed point, horizontal pass first, normalized to
(x - 127.5) / 127.5 and rounded to BF16, and cut into 14 x 14 patches with the frame repeated for the temporal
size of 2 (1176 values per patch).

The tower: a linear patch embedding (1176 to 1536), a 32 x 32 position table sampled bilinearly at each patch's
centre, a pre-norm, and 50 pre-norm blocks of 16 heads of 96 with 2-D NeoX RoPE (base 10000; the first half of
the rotary pairs turns with the column, the second with the row, both counted from 1) and an MLP of 8960 with
exact GELU. Blocks 3, 7, ..., 47 and 49 attend over the whole image; the others within 32 x 32-patch tiles of
the grid (the last row and column of tiles may be smaller). After a post-norm, each 2 x 2 group of patches is
concatenated (6144), passed through two linears with GELU after each (to 4096), projected to the text width
(6656) and normalized without a gain (eps 1e-5). Each image is encoded on its own: attention never crosses
images, so a prompt's images do not change each other's rows.

The weights stay as the package stores them: the attention projections and the MLP's second linear MXFP8 (E4M3
codes, a power-of-two scale per 32 values), its first linear NVFP4 (run W4A16), the patch embedding, position
table, adapter and projection BF16; 1.61 GiB on the GPU. The residual and the norms are FP32; attention runs on
BF16 MMAs with FP32 accumulation. `--vision-act` (or `QUENCH6K_MUSE_VISION_ACT`) picks the activations of the
MXFP8 layers:

| `--vision-act` | MXFP8 layers' activations |
|---|---|
| `bf16` (default) | BF16 (W8A16) |
| `mxfp8` | MXFP8 per 32 values, scale 2^ceil(log2(amax / 448)), as vLLM serves the package (W8A8) |

Against an FP32 reference of the dequantized weights (four test images, 24 to 2150 rows each): `bf16` rows
have cosine 0.9956 to 0.9983 and relative RMS 0.058 to 0.094; `mxfp8` rows 0.955 to 0.992 and 0.12 to 0.27;
vLLM's rows 0.959 to 0.987 and 0.16 to 0.29 (most of the distance is built in the last two blocks, where
the stream grows from a few hundred to 10^5). Teacher-forcing the text model on the four image fixtures with W4A16 MLPs, against an
FP32 reference of the whole model fed the reference's image rows, top-32 KL is 6.7e-4 with `bf16` rows,
1.1e-3 with `mxfp8` rows, 1.9e-3 with vLLM's rows, and 2.5e-3 for vLLM itself.

`quench6k muse vision --model DIR --image FILE ...` encodes images and prints the time (`--repeat N`: the median,
and a check that the rows are bit-identical); `--reference DIR ...` instead reads a fixture's `pixel_values.npy`
and `grid_thw.npy`, checks the preprocessing of `--image` against them bit for bit and compares the rows with its
`embeds.npy`; `--out DIR` writes the rows, `--dump DIR` the stream after each block, and
`QUENCH6K_MUSE_VISION_PROFILE=1` prints the time per stage. `score --reference-rows` uses a fixture's stored
image rows instead of the encoder. Encoding one image takes 22 ms for 24 rows, 48 ms for 391, 274 ms for 2150
and 580 ms for 4096 (`mxfp8`: 16, 40, 233 and 519 ms).

### Nemotron 3 Super / Munin 2.0

NVIDIA's Nemotron 3 Super 120B-A12B (`nemotron_h`: 88 pre-norm residual blocks, 40 Mamba-2 mixers, 40 MoE
blocks of 512 relu² experts in a 1024-wide latent space plus a shared expert, 8 attention layers with 32
query and 2 key/value heads and no positional encoding; one MTP layer) loads from ModelOpt
MIXED_PRECISION exports:

| Checkpoint | |
|---|---|
| [nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) | NVIDIA's release: NVFP4 routed experts, FP8 or BF16 elsewhere, BF16 MTP layer (80 GB) |
| [danish-foundation-models/munin-2.0-nvfp4](https://huggingface.co/danish-foundation-models/munin-2.0-nvfp4) | Munin 2.0, a finetune quantized with the same layer map |

Each projection keeps the format its tensors have: the routed experts NVFP4 as stored (stacked per
layer); FP8 E4M3 projections with one scale per tensor as FP8 (the scale in every 128 x 128 block of the
block-scaled FP8 format, so the values are the checkpoint's); an NVFP4 dense projection (one shared
expert) as BF16 code x block scale, which is exact, with the global scale on the output; BF16
projections quantized at load to INT8 with a scale per 64 weights (`QUENCH6K_NEM_INT8`: name fragments,
`all` (default) or `none`; the routers stay BF16). The MTP layer's BF16 experts are quantized to NVFP4 at
load (`QUENCH6K_NEM_MTP=0` does not load the layer). The activations stay BF16 (matmul inputs) and F32;
the checkpoint's `input_scale` tensors are not used. About 67.8 GiB of weights go to the GPU (66.2 GiB
without the MTP layer); the BF16 embedding (1 GiB) stays on the host, memory-mapped, and each step
uploads its rows. `quench6k nemotron plan --model DIR` prints the memory by part from config.json and
hf_quant_config.json alone.

The residual stream is F32 (the transformers model keeps it in BF16), and so is the sum of an MoE block's
routed and shared outputs (BF16 + BF16 there); the block norms read the F32 stream and round once. Per
sequence, the attention layers' keys and values are cached in BF16 (9 KiB per position for the 8 attention
layers and the MTP layer) or, with `--kv fp8`, as FP8 E4M3 with a scale per position and KV head (4.6
KiB); the checkpoint's static `k_scale` / `v_scale` (all 1.0) are not used. The cache is reserved for the
sequence's capacity and mapped as positions are used; the Mamba layers' SSM states (F32), convolution
states and the records of a verification step take 190 MiB, allocated with the sequence. With BF16 caches,
8 sequences of 262,144 positions take 19.5 GiB (plus up to two state snapshots each). Prefill is chunked
at multiples of 2048 positions (`CANON_CHUNK`, `NemotronModel::prefill`), and up to 8 sequences of up to
16 tokens each step together (`NemotronModel::forward_batch`), every projection of such a step through the
GEMV, whose rows do not depend on each other. The recurrent states cannot be rewound, so prefill is
canonical as for Inkling 2: each whole aligned chunk advances the sequence's canonical frontier and
snapshots its Mamba states (190 MiB; a sequence keeps the lowest and the latest), and `State::rewind`
reuses a cached prefix only up to a multiple of 2048 at most the common prefix and the frontier, restoring
the snapshot there. A turn thus recomputes up to 2047 cached prompt tokens plus the previous reply, and
its results depend only on its tokens. A prefill step may take several whole aligned chunks (not a
sequence's first, so the snapshots stay where they were): the workspace's step size sets how many
(`QUENCH6K_NEM_MAXT` for the commands, default 2048; the server's is 8192, used while no other request
decodes, one chunk per call while others do), and a row's bits are the same either way. Steps of up to
16 tokens per sequence (decode and verification) run as CUDA graphs captured per shape
(`QUENCH6K_NEM_GRAPHS=0`: eagerly).

`quench6k nemotron generate` (greedy, `--think on|off|low` for the chat template, `--ids` for token ids),
`bench` (`--seqs N` decodes N sequences in batched steps, `--drafts K` with MTP drafts, `--json FILE`
one record per context, sequence count and draft count with the GPU's clocks, temperature and power:
[bench/README.md](bench/README.md)) and `score` (teacher-forced distributions,
oracle.distributions/1) run the model; `--dump-dir DIR` (or `QUENCH6K_NEM_DUMP=DIR`) appends the hidden
states after each layer (`lanes-NN.bin`, F32 [tokens, 4096]) and after the final norm (`final.bin`) for
comparison with a reference's per-layer dumps.

The MTP layer drafts (in the server up to `QUENCH6K_NEM_DRAFTS` per pass, default 4, at most 7; the
server's `--drafts` does not apply; `QUENCH6K_NEM_MTP=0` does not load the layer).
Every step keeps the layer up to date: its input at position q is the main model's final-norm output at q
(F32) and the embedding of the token at q + 1, through enorm / hnorm, eh_proj, an attention block with its
own cache row and an MoE block; a draft is the LM head's argmax after final_layernorm, and further drafts
feed the layer's own normed output back (`QUENCH6K_NEM_MTP_H=pre` feeds the unnormed residual instead: 19%
acceptance against 57%). Verification steps (`NemotronModel::verify`) leave the Mamba states at the step's
start and record its rows; `NemotronModel::commit` keeps the accepted rows (the kernels replay them first
in the next step) and drafts from the next token, with each draft's probability for the draft policy. A
verified row's logits are bit-identical to a plain step's, so drafted greedy output equals plain greedy
output (`quench6k nemotron spec-check`), alone or batched (`batch-check --verify W`).

`quench6k serve --model DIR` detects the model and serves up to `--slots` requests at once in the slot
scheduler (canonical prefill and prefix reuse as above, batched decoding with MTP drafts, tool calls and
reasoning through the chat template, `--kv bf16|fp8`); steering, adapters, vision, edits and stored
contexts are not available for it. The chat template's `truncate_history_thinking` (earlier turns'
reasoning left out of the prompt) is off unless `QUENCH6K_NEM_TRUNCATE_THINKING=1`, so a conversation's
prompt continues the previous one and its cached prefix is reused.

`nemotron bench` compares settings in one process with `QUENCH6K_NEM_AB`: feature masks (`maskA,maskB`;
the optional parts of a step, `forward::F_*`, all on by default) or sets of items separated by `;` (an item
`features=MASK` or a kernel variant `key=value`, e.g. `nem.thin=0`), timed A B .. B A for
`QUENCH6K_NEM_AB_ROUNDS` rounds (default 2) after a warm-up run of each, decoding from one restored prefill;
every setting's tokens must equal the first's. `QUENCH6K_NEM_AB_PREFILL=1` times prefills only and
compares their caches, Mamba states and last logits bitwise. Development notes: [dev/KBENCH.md](dev/KBENCH.md).

## Server options

| Option | Default | |
|---|---|---|
| `--model DIR` | | Checkpoint directory |
| `--listen ADDR` | `127.0.0.1:8080` | |
| `--name NAME` | `quench6k` | Model name in `/v1/models` |
| `--context N` | 65536 | Longest prompt + completion, per slot |
| `--slots N` | 2 | Concurrent requests (1 to 8), each keeping its conversation on the GPU |
| `--plan-tokens N` | 16384 | Completion tokens a request's memory plan counts on (see below) |
| `--prefill-share F` | 0.5 | Share of GPU time a new prompt's prefill gets while other requests decode (1: they pause) |
| `--prefill-piece-ms N` | 125 | Mistral 5, Muse Glimmer: while other requests decode, one prefill call takes about this long, so they pause at most that long at a time (0: whole chunks) |
| `--kv bf16\|fp8` | `bf16` | Attention KV cache format (global flag, before `serve`); FP8 halves its memory |
| `--drafts N` | 6 | Longest speculative draft; each round picks 1..N |
| `--default-max-tokens N` | 65536 | Completion limit when a request sets none |
| `--tool-retries N` | 2 | Regenerations of a malformed tool call |
| `--no-thinking` | | Chat requests do not think unless they set `enable_thinking` or `reasoning_effort` |
| `--cache-host-gib N` | 16 | Host memory for stored contexts waiting to be written to disk (without `--cache-dir`: for all stored contexts) |
| `--cache-dir DIR` | Mistral 5, Muse Glimmer: `$XDG_CACHE_HOME/quench6k/slot-contexts` | Disk tier for stored contexts, kept across restarts; not inside a git checkout |
| `--cache-disk-gib N` | 200 | Most disk space for the disk tier (0: no limit) |
| `--cache-max-age-days N` | | Deletes stored contexts unused for N days |
| `--chat-template FILE` | | Overrides the checkpoint's `chat_template.jinja` |
| `--steering FILE` | | Steering pack to load |
| `--strength X` | pack default | Strength of the steered model |
| `--steered-name NAME` | `<name>-steered` | Model name that applies the pack |
| `--adapter DIR` | | Served as a second model on the same weights ([Adapters](#adapters)): a PEFT LoRA directory (`adapter_config.json`, `adapter_model.safetensors`; a rank-1 adapter on the output projections for Flash-Next, a projection adapter for Qwen4), or for Mistral 5 an abliteration edit file (`abliteration_edit.safetensors`, or a directory holding it) |
| `--adapted-name NAME` | `<name>-adapted` | Model name that applies the adapter |
| `--capture-dir DIR` | | Enables activation capture requests |
| `--no-vision` | | Skips the vision tower (image and video requests are rejected) |
| `--image-max-pixels N` | 4194304 | Largest image area after resizing (each 32×32 block is one token) |
| `--video-max-frames N` | 128 | Most frames sampled from a video (2 per second) |
| `--unload-idle SECS` | | Unloads the model after this many seconds without requests (see [Unloading](#unloading)) |
| `--idle-context-gib N` | no cap | Device memory idle slots' conversations may hold together; beyond it the least recently used move out (see [Device memory](#device-memory)) |
| `--idle-context-minutes N` | never | Moves a slot's conversation out of device memory once the slot has been idle N minutes |

Attention-cache memory is used per token a slot holds, not reserved per slot: about 18 KB per token
with `--kv fp8` (36 KB with BF16). With `--context 262144 --slots 8 --kv fp8`, the weights and the
vision tower, about 12 GB remain for conversations (some 600K tokens); idle slots give up theirs
when that runs out (see [Context cache](#context-cache)).

Requests start by plan: a request starts only when its prompt plus its expected completion
(`--plan-tokens`, at most its `max_tokens`) fits in device memory next to the plans of the running
requests, counting what idle slots hold as free. Otherwise it waits for a running request to finish,
so a newer request never cuts a running one short. A request alone always starts. A completion longer
than its plan grows into free memory; only if none is left does it fail.

### Slots for Inkling 2, Hy4-flash, Flint, Nemotron-H and Mistral 5

These models (and Muse Glimmer) run in a scheduler of their own over their engines
(`crates/cli/src/serve/slots.rs`), with the same policies:

- Up to `--slots` requests at once, each slot with its own sequence state and cached prefix. A request
  goes to the free slot whose conversation it continues (the slot holds the most of its prompt, and at
  least half of what the slot holds is that prompt's beginning), else to the least recently used one:
  a conversation's slot is not taken by another that only shares its beginning (a system prompt, a
  template header). With an adapter (Mistral 5), a slot's cached conversation serves only requests of
  its own model name (base or adapted); taken by the other, the slot starts empty. `--context` is each
  slot's capacity (prompt + completion).
- Prompts take turns in round-robin order, one engine chunk per turn under contention. After
  each call the worker checks for new requests, even when no request is decoding. A newly admitted
  prompt can start at the next boundary of a long prefill. The engine keeps its usual chunk
  boundaries (8192 tokens by default on Nano). All prompts together share GPU time with decoding
  according to `--prefill-share`.
- Prefill in pieces (Mistral 5, Muse Glimmer): while other requests decode, a prompt's chunks are cut
  into calls of about `--prefill-piece-ms` (125 ms) each, so a long prompt (an agent's tool output at
  700K context, where one 8192-token chunk takes over 3 s) pauses the decoding streams for about that
  long at a time instead of for a whole chunk. The scheduler fits what a call costs (a fixed part, about
  35 ms on Nano, mostly reading the expert weights once, and a part per token that grows with the
  context) over the calls it runs, and sizes each piece from that at the prompt's position: about 1000
  tokens at 32K context, about 230 at 700K. A piece's fixed part is at most 35% of it (shorter targets
  make longer pieces). Pieces end at multiples of 128 positions, never cross a chunk boundary, and each
  piece, and what it leaves of its chunk, has more than 64 tokens (Nano's few-row steps take other
  kernels). These engines' rows do not depend on how a prompt is split into calls: a prompt prefilled
  in pieces gives the same logits, state and output as in whole chunks (checked with
  `QUENCH6K_SPLIT_CHECK`). The fixed part per call makes a piece-wise prefill slower for the prompt
  itself (about 75% of the chunk rate at 700K); `--prefill-share` still splits the time. With nothing
  decoding, prompts prefill whole chunks (several in one call for a prompt alone) as before. The other
  models prefill canonical chunks only.
- The decoding requests step together, each with its own drafts (the checkpoint's drafter as each
  request's own draft policy decides, or prompt lookup; request field `mtp`) and sampling. A request's
  tokens never depend on which others share its steps: concurrent greedy requests give the same text
  as alone.
- Drafts under batching: a batched step's time is shared out by what each sequence costs it (the
  scheduler fits step time = a + b x rows over recent steps: each sequence pays the fixed part split
  evenly plus its own rows), which is the time its draft policy sees; and while several sequences step
  together, a sequence verifies no more drafts than pay for their rows at the batch's plain rate
  (seqs / (a + b seqs) tokens per second), from its own acceptance rate. Alone, the draft policy
  decides as before.
- Memory: a request starts when its plan fits next to the running requests' plans in free device
  memory and what idle slots hold; when the device is full, idle slots give memory up, least recently
  used first (memory mapped past what a slot holds, then its whole context: into the context store for
  Mistral 5 and Muse Glimmer, below; the other models' cached prefix is lost). A request that does not
  fit waits for running ones to finish.
  Image encoding can need extra temporary memory beyond the token plan. If allocation fails, the
  scheduler trims unused mappings, including those on the selected slot, then moves out other idle
  contexts in order of last use. It retries as memory is reclaimed. As a last resort it can save
  the selected prefix to the context store and restore it after encoding. If running requests still
  hold the space, it waits until a prefill or request ends.
  With growable states the per-request limit is device memory as well as `--context`. At start, once
  the weights and workspace are loaded, the server measures how many positions one sequence fits
  (free device memory with every slot's sampler and one state allocated, less the scheduler's 1 GiB
  headroom and the mapping granularity); when that is less than `--context`, it serves that many,
  rounded down to whole prefill chunks, and logs `context capped to N positions (--context M)`. The
  capped context is what `/v1/models`, `/props` and `/tokenize` report and what requests are checked
  and their budgets clamped against; a smaller `--context` stays as given. A prompt that still cannot
  fit alone (memory taken since) fails at once, and a request that runs out of memory with nothing
  else holding it fails, both with the positions one sequence fits on the device. Cancellation, stop
  tokens and budgets are per request, and an error in one slot resets only that slot.
- The engines run one batched step (`forward_batch`; Nemotron-H's `verify`) for the decoding sequences
  (and Inkling's and Hy4-flash's drafters one pass, `draft_batch`; Nemotron-H's MTP layer one pass,
  `commit`), with growable states: a sequence's full-length
  caches are mapped as it grows, so slots share the device memory by their actual lengths.
  - Hy4-flash: about 17 KB per position plus about 150 MB per sequence. With the weights and an
    eight-slot workspace loaded, about 4.5 GB remain on a 96 GB card: some 200K positions for one
    sequence after the headroom (`--context 262144` is capped to 198656), or about 17K each for eight.
  - Inkling 2: 36 KB per position plus 3.1 GB per sequence (rings) and a boundary snapshot; with eight
    sequences about 51 GB stay for positions (some 1.4M in all: one of 1M, or eight of 128K).
    Prompts prefill canonically (chunks at multiples of 2048 positions), so output depends only on a
    conversation's tokens, not on what was cached.
  - Flint: 28 KB per position (BF16 caches; about half with `--kv fp8`) plus the sliding rings (up to
    560 MB per sequence).
  - Nemotron-H: 9 KiB per position (BF16 caches; 4.6 KiB with `--kv fp8`) plus 190 MiB of Mamba states
    per sequence and up to two snapshots of them. Prompts prefill canonically as for Inkling 2; while no
    other request is active, a prefill call takes up to four whole chunks (8192 tokens).
  - Mistral 5: 6436 bytes per position (FP8 caches and indexer keys, the MTP layer's BF16 cache)
    plus 30 MiB of recurrent state per sequence and up to four snapshots of it: the scheduler takes one
    before a prompt's last prefill chunk and one at its end, and a sequence keeps the latest four (the
    last two prompts'). Every row is independent of how a sequence is split into steps, so a cached
    prefix is reused at any position (the live sequence, or a snapshot below the new prompt's first
    difference or first changed image) with the bits of a cold prefill: the same prompt again, a
    regenerated answer or an edited last message reuses all of the prompt but its last chunk (at most
    8192 tokens). Steps of several sequences run eagerly (one
    sequence: CUDA graphs); the MTP layer catches up and drafts for all of them in one pass.
- A multi-chunk prefill call (Nemotron-H) stops before the chunk holding the prompt's last token, and
  the engine may snapshot there (Mistral 5, Muse Glimmer: before the prompt's last call, a piece or a
  chunk), so the same prompt again reuses all but its last chunk (or piece). Engines that prefill canonically keep their chunk-boundary snapshots as before.
- Context store (Mistral 5 and Muse Glimmer): a slot's conversation is saved, with its cache rows,
  recurrent states or rings and their snapshots, tokens, image keys and adapter variant, once the slot
  has been idle 2 seconds with nothing running (60 seconds while other requests run; their steps go on
  during that save: its copy runs on a thread and a stream of its own, and the slot's next request or
  a reclaim of its memory cancels or waits for it), and at least ten times its copy's estimated time (2 GB/s: about 30
  seconds for 1M Mistral 5 positions, so a quick agent loop is not copied and written after every turn), before a request overwrites most of it, before its device memory is given
  up (memory pressure, the idle limits, `POST /v1/memory/free`, the dashboard), at unload and at
  shutdown (changed conversations, most recently used first, for at most 40 seconds, then pending disk
  writes). An unchanged conversation is not saved again, and a save replaces the entry of the same
  conversation it extends. A request whose prompt a stored context serves by more than a chunk / 8
  (and more than 1/32 of it) beyond what its slot reuses restores it (a host-to-device copy) instead of
  prefilling: from where it was, or from one of its snapshots for a retried or edited turn. While other
  requests decode, that copy runs on a thread and a stream of its own, beside their steps, and the
  request's prefill starts once it is done (a request that goes away meanwhile cancels it). The store
  uses the context cache's tiers, format and limits ([Context cache](#context-cache)): `--cache-host-gib`,
  `--cache-disk-gib`, `--cache-max-age-days`, and `--cache-dir`, which defaults for these models to
  `$XDG_CACHE_HOME/quench6k/slot-contexts` (else `~/.cache/quench6k/slot-contexts`) so that their files
  and the Flash-Next and Qwen4 contexts do not count against each other. Entries are keyed by the
  checkpoint (weights, adapter and drafter contents) and the engine's layout, so a restart, a model
  switch in `serve-models` or an unload and reload continue from them; a restored conversation
  continues with the bits of the live one. The store refuses a directory inside a git checkout.
- Each admission logs one line of counts and positions (no token contents), for example
  `reuse: mistral5 slot 2, prompt 41230: reused 32768 (slot held 41300, 41229 in common); best other
  slot 0: 5120 of 9000 in common; best stored: 30000 in common, 24576 usable; less: 41229 wanted: the
  recurrent state goes back only to snapshots`: what was reused (or `restored N from the context store
  in S s`), the slot's and the best other slot's and stored context's common prefix with the prompt,
  and why less than the common prefix was reused (another slot busy or holding only a shared
  beginning, the other adapter variant, an image changed at a position, the engine's rewind rule, a
  stored context giving too little more, a failed restore).

## HTTP API

- `GET /` opens the embedded dashboard. Each tab has a direct link and works with browser Back and
  Forward. Alpine.js and ECharts are vendored into the binary.
  - **Live** (`/#live`) shows current throughput, queue depth, slot activity and session counters.
  - **History** (`/#history`) compares visible-range usage with lifetime totals for the statistics
    directory. Live and History remember separate time ranges while the page is open. Their prefill,
    generation and request charts share a cursor and zoom window. Scroll or drag the slider to inspect
    a selection. **Reset zoom** resumes the moving view.
  - **Models** (`/#models`) shows lifetime usage by requested name and, on a multi-model server,
    the catalog and load controls.
  - **Memory** (`/#memory`) shows the [device memory breakdown](#device-memory), idle limits and
    per-slot context controls.
- `GET /stats`: dashboard JSON with one-second live samples and durable minute history, collected
  without a browser open. `?range=SECONDS` selects up to the retention limit (default 3600).
  `?since=TIMESTAMP` filters samples newer than that Unix timestamp in milliseconds; incremental
  requests are intended for live ranges. Long ranges are downsampled to about 1800 points: throughput
  averages, peak concurrency/queue/KV memory, summed request and token counts. `sample_interval_ms`
  describes the long-range resolution; live responses can include archived minute data before their
  in-memory samples. Pan, zoom and hover remain linked between charts; tooltips omit zero-rate slots.
  The usage table totals the visible samples, including a zoomed range, at sample boundaries.
  `totals` persist across restarts; `session_totals` cover the current process. `requests` counts
  JSON generation HTTP requests, including rejected requests; `generations` counts completed attempts
  (tool-call retries count again). Input/prompt and cached token counts cover completed attempts;
  output and uncached prefill tokens include in-flight work. No prompt text or output content is stored.
  `usage_by_model` has the lifetime usage of each model name requests named (the base model and the
  adapted or steered one apart): `requests`, `generations`, `prompt_tokens`, `cached_tokens`,
  `generated_tokens`, `errors`, `busy_ms` (prefill plus decode time) and `last_used`, recorded since
  `usage_by_model_since`; what a statistics directory held before (written by an older server) is
  `usage_before_by_model`, not attributed to a name. Here `requests` counts requests that reached
  generation.
  Statistics use embedded tsink with a 32 MiB engine memory budget and durable WAL writes. Configure
  `--stats-dir` (default `$XDG_STATE_HOME/quench6k/stats`, or `~/.local/state/quench6k/stats`) and
  `--stats-retention-days` (default 31). Use a distinct directory for each server. Minute aggregates
  are immutable; the current minute and cumulative totals are checkpointed atomically every sample
  and on graceful shutdown. Abrupt termination can lose activity since the last checkpoint (normally
  about one second). Lifetime totals remain after graph retention expires. Persistence failures are
  logged and shown in the dashboard as `server.storage_error`. Disk work runs outside inference and
  history locks; concurrent historical scans are limited to two.
- `GET /v1/memory`, `POST /v1/memory/free`, `POST /v1/memory/limits`: device memory by what holds it,
  and moving idle conversations out of it (see [Device memory](#device-memory)).
- `GET /health`: `{"status": "ok", "model": "loaded"}` once the server is up; `model` is `loaded`,
  `loading` or `unloaded` (see [Unloading](#unloading)).
- `POST /v1/unload`: unloads the model and answers `{"status": "unloaded"}` once it is gone.
- `GET /v1/models`, `GET /v1/models/{id}`: the served model names, each with its context limit in
  `max_model_len` (as vLLM) and `context_length` (as OpenRouter): `--context`, or less when one
  sequence does not fit that many positions on the device (see above).
- `GET /props`: the same limit as llama.cpp reports it (`n_ctx`, `default_generation_settings.n_ctx`),
  with `total_slots` and `model_alias`.
- `POST /v1/chat/completions`: OpenAI chat completions, streaming with `"stream": true`. Reasoning is
  returned in `reasoning_content`, tool calls in `tool_calls`; `usage.prompt_tokens_details.cached_tokens`
  counts prompt tokens served from the context cache.
- `POST /v1/messages`: Anthropic messages (system, content blocks, `thinking`, `tool_use` /
  `tool_result`, `stop_sequences`), streaming with the Anthropic event types.
- `POST /v1/messages/count_tokens`: `{"input_tokens": n}`, the prompt's tokens after the chat template
  and image and video expansion.

- `POST /v1/completions`: OpenAI (legacy) completions of a raw `prompt` (a string, special tokens
  written as text, or a list of token ids), streaming with `"stream": true`. No chat template and no
  reasoning or tool-call parsing; `logprobs`, `echo` and `n` > 1 are rejected.
- `POST /tokenize`: `{"tokens": [...], "count": n, "max_model_len": c}` for `messages` (through the
  chat template, as a chat request would be prompted) or a raw `prompt` / `content` string.
- `POST /detokenize`: `{"tokens": [...]}` to text, returned as `prompt` (vLLM) and `content` (llama.cpp).
- `GET /metrics`: Prometheus counters per slot (generations, prompt tokens, prompt tokens served from
  the cache, generated tokens, prefill and decode seconds, attention-cache bytes in use), failed
  generations, the waiting and running requests, the model state (`quench6k_model_loaded`: 0
  unloaded, 1 loading, 2 loaded) and reloads after an unload.

### Device memory

The dashboard's **Memory** tab shows what holds the device's memory, from the engine's own
accounting, refreshed every two seconds (`GET /v1/memory`: the GPU worker's report, renewed every
0.5 s and whenever a request starts or ends or a slot's context comes or goes). Every byte of the
device is in one category:

| Category | |
|---|---|
| `weights` | What the model load keeps on the device: weights, drafter or MTP head, vision tower, tables built at load |
| `buffers` | Everything else the process allocated besides the contexts: workspaces, each slot's fixed state, samplers |
| `running_contexts` | Context memory of slots running a request (attention caches; for the slot scheduler's models, the slot's whole sequence state) |
| `idle_contexts` | The same for idle slots: conversations kept for their next turn |
| `snapshots` | Recurrent-state snapshots along the conversations (Flash-Next, Qwen4) |
| `other` | Device memory in use that the process did not allocate itself: the CUDA context, kernels, CUDA graphs, allocation rounding, other processes |
| `free` | Free device memory (`cudaMemGetInfo`) |

The response also has `device` (`total`, `free`, `used`), `process_allocated`, per-slot `slots`
(`kv_bytes`, `snapshot_bytes`, `tokens`, `running`, `idle_seconds`), `freeing` and `limits`. `freeing`
is `store` when moved-out conversations go to the context store (Flash-Next and Qwen4 with
`--cache-host-gib` or `--cache-dir`, Mistral 5 and Muse Glimmer; `store` then reports its entries and
tiers) and `drop` otherwise (Inkling 2, Hy4-flash, Flint and Nemotron-H have no context store: a
dropped conversation is prefilled again when it goes on).

- `POST /v1/memory/free` with `{"slot": i}` (the slot's `id`) or `{}` (every idle slot) moves idle
  conversations out of device memory. The next turn reloads retained contexts. A conversation without
  a snapshot, or one too large for both tiers, is dropped and prefilled again on its next turn.
  The response reflects what remains in the store after all requested slots have been released.
  A slot running a request is never touched (asking for it is HTTP 409). The GPU worker does it between
  steps; the answer lists what it moved (`freed`: `slot`, `tokens`, `bytes`, `stored`: the tokens the
  store holds, up to the conversation's last snapshot, or null when dropped) and the new `memory`.
- Limits: `--idle-context-gib` caps the memory idle conversations hold together (the least recently
  used move out first); `--idle-context-minutes` moves a conversation out once its slot has been idle
  that long. Both are off by default. `POST /v1/memory/limits` with `{"idle_context_gib": g,
  "idle_context_minutes": m}` (null: no limit) changes them while serving, or `{"reset": true}` returns
  to the command line's; the dashboard's Limits panel does the same. Changes are saved per model name in
  `memory-limits.json` in the statistics directory (`--stats-dir`) and apply over the command line's
  values at the next start. Admission is unchanged: idle conversations count as free memory for a
  request's plan either way.

Moving a large conversation to the store copies it to host memory on the GPU worker, so running
requests pause for that long (its size over the host link's bandwidth; contexts already in the store
are released at once).

### Unloading

`POST /v1/unload`, or `--unload-idle SECS` without requests, frees the model's device and host memory
while the server keeps listening. It waits until no request is running or queued (requests queued
before it finish first), writes the slots' contexts to the context store as a shutdown does, and drops
the model; the CUDA context itself (well under 1 GB) stays. The next generation request loads the
model again and is processed once loading finishes; requests arriving meanwhile queue behind it, and
a request whose prompt was stored continues from the store. If loading fails, the waiting requests
get the error and the next request tries again. Tokenizing, `/health`, `/metrics` and the dashboard
answer without loading the model.

### Several models

`quench6k serve-models --catalog FILE --listen ADDR [--settle SECS]` serves every model of a catalog
from one endpoint and loads none at start. Each model runs as its own `quench6k serve` process on a
local port, one at a time; requests (streams included) pass through to it.

```json
{"settle_secs": 60,
 "models": [
   {"args": ["--model", "/models/qwen", "--name", "qwen", "--context", "262144", "--kv", "fp8"]},
   {"args": ["--model", "/models/inkling", "--name", "inkling", "--context", "131072"], "env": {}}
 ]}
```

`args` are `serve` arguments without `--listen`; `env` adds environment variables. A model's names (its
`--name`, and the adapted or steered name with `--adapter` or `--steering`) and context come from them.

- `GET /v1/models` and `/v1/models/{id}` answer from the catalog without loading anything: names,
  `context_length` / `max_model_len`, and `loaded`. `/health` reports the loaded model and its state.
- The context listed is the catalog's `--context` until the model has loaded once; then it is the
  context its server reports (less when one sequence does not fit `--context` on the device). The
  learned value is kept in `$XDG_STATE_HOME/quench6k/serve-models-contexts.json` (default
  `~/.local/state/quench6k/`), keyed by the entry's `args` and `env`, so after a restart the first
  `/v1/models` already lists it; a changed entry lists its catalog context until it loads again, and
  every load refreshes it.
- A request names its model (the body's `model`). Nothing loaded: that model loads and the request
  waits for it. Another model loaded: the server switches (stopping that model's process, which frees its
  memory, then loading the requested one) only when the loaded model has been idle, with no request
  running, for the settle period (default 60 s). Until then the request is rejected with HTTP 503, code
  `model_switch_blocked` (`overloaded_error` on Anthropic paths) and a `Retry-After` header.
  The server discards the rejected request. Switching requires a new request.
- Reads (`GET`, such as `/`, `/metrics`, `/stats`) go to the loaded model and never load one; they do
  not count as use, so an open dashboard does not keep a model from settling. With none
  loaded, or with `?model=` naming another model than the loaded one, they get HTTP 404 (what clients
  probing for endpoints such as llama.cpp's `/props` expect from a server without them). Other requests
  without a model go to the loaded model; with none loaded they get HTTP 400 `no_model_loaded`.
  `/` with no model serving shows a status page of serve-models instead (see below).
- By hand: `POST /v1/load` with `{"model": NAME}` loads that model without waiting for the settle
  period and answers at once (HTTP 202 while it loads, 200 when it is already loaded); `POST /v1/unload`
  stops the loaded model. Both refuse with HTTP 409 `model_busy` while a request runs or a model loads.
  `GET /health` gives the loaded model, its `state` (`unloaded`, `loading`, `loaded` or `failed`, with
  `error`), the running requests and the catalog's `models`. The loaded model's dashboard (`/`) has a
  model drop-down with Load and Unload buttons on the **Models** tab.
- `/health` also has `load`, the backend's load: `phase` (`waiting` while the previous model's process
  stops, `starting`, then the server's own `reading weights`, `building`, `sizing context`, `opening`,
  and `ready` or `failed` with `failed_in`), `waiting` (what for), `elapsed` (seconds since it was asked
  for), `server_elapsed` and `bytes` (the model server's clock and the model-file bytes it has read),
  `expected_seconds` and `expected_bytes` (the entry's last load, kept in the state file with the
  contexts), and `took`. The model server reports these to serve-models through a file named by
  `QUENCH6K_LOAD_PROGRESS` (any `quench6k serve` writes one when that variable is set).
- `/` follows all of it without a reload: while no model serves it shows the load in progress (phases,
  progress against the last load, weights read, elapsed, what it waits for), a failed load with its
  error, or the picker; once the model serves, the same address turns into its dashboard, which turns
  back into the status page when the model is unloaded or another one starts loading.
- `GET /usage`: the usage of every catalog model by name (as `usage_by_model` above, plus `loaded`), read
  from each entry's statistics directory (`--stats-dir`, or the default one), and per entry its
  directory's `totals` and `before_by_model`.
  Both the load status page and the dashboard show the table on **Models**.
- A failed load is reported to the waiting requests and on `/health`; the next request tries again
  (`/health` keeps reporting the failure in `load` until the next load).

A prompt of as many tokens as the served context (`--context`, or the capped one) or more is rejected
with HTTP 400 and code `context_length_exceeded`.

### Request fields

| Field | Default | |
|---|---|---|
| `temperature` | 1.0 | 0: greedy |
| `top_p` | 0.95 | |
| `top_k` | 20 | Capped at 64; 0: 64 |
| `min_p` | 0.0 | |
| `presence_penalty` | 0.0 | Subtracted from the logits of tokens already generated (−2 to 2) |
| `repetition_penalty` | 1.0 | Divides positive and multiplies negative logits of tokens in the prompt or output |
| `seed` | random | |
| `max_tokens` / `max_completion_tokens` | `--default-max-tokens` | Capped by the context |
| `stop` | | String or list of strings |
| `tools` | | OpenAI function tools |
| `chat_template_kwargs.enable_thinking` | template default (off with `--no-thinking`) | Anthropic: `"thinking": {"type": "enabled"}` |
| `reasoning_effort` | template default (`xhigh`) | `low`, `medium`, `high` (as `xhigh`) or `xhigh`; `none` and `minimal` turn thinking off |

Extensions:

| Field | |
|---|---|
| `"mtp": false` | Plain decoding instead of speculative |
| `"steering": {"steering_strength": x}` | Steering strength for this request (needs `--steering`) |
| `"capture": {"name": "..."}` | Writes an activation capture (needs `--capture-dir`) |
| `"return_progress": true` | Streams prefill progress chunks (`prompt_progress`, as llama.cpp's server) |

Images and videos are sent as data URLs in `image_url` / `video_url` content parts, or as Anthropic
base64 image blocks. Video needs `ffmpeg` and `ffprobe` on the `PATH`.

## Decoding

A request that runs alone decodes speculatively: the MTP head drafts up to `--drafts` tokens, the
model verifies them in one step, and the draft length adapts to the observed acceptance. Greedy output
is identical to plain greedy decoding; sampled output has exactly the distribution of plain sampling.
Penalties are applied in the verification step, so they keep this property.

Concurrent requests decode speculatively together: each drafter runs, then one batched verification
step covers every request's drafts, and each request accepts and samples on its own. They draft the
same length per round, chosen per number of running requests (more requests verify more rows per
draft token, so they draft shorter; at most 32 rows are verified, in 16-row slices of the decoding
kernels, so greedy output stays identical: up to 6 drafts for 2 to 4 requests, 5 for 5, 4 for 6, 3
for 7 and 8). Requests with plain decoding (`"mtp": false`, capture) take batched plain steps
alongside.

Qwen prompts take turns in round-robin order. The worker checks for new requests between
prefill slices of about 8192 tokens, or 4096 while other requests decode. The combined prefill
share of GPU time defaults to half (`--prefill-share`). Capture and DFlash requests still prefill
their whole prompt in one turn.

`--dflash DIR` (any command that decodes speculatively) drafts with the
[DFlash 2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) block drafter instead of the MTP
head: five dense layers draft 7 tokens in one pass, conditioned on the outputs of target layers 5, 15,
25, 35 and 45 (captured during verification) through a 2048-position K/V window, and a candidate
selector picks one path through each position's top 16 tokens. Verification is unchanged, so the
output is too; `--drafts` may then be up to 7. The drafter was trained on Qwen's model: on Swift it
accepts 8–10% more tokens per round than MTP on chat prompts, but a round costs more (drafting about
1.4 ms), so it is about 8% slower, and the service keeps MTP.

## Tool calls

Every `<tool_call>` in a response is checked: it parses, is closed, names a declared function, has the
required parameters, and its argument types match the schema. A failing call is regenerated from just
before `<tool_call>` with a new seed and a temperature of at least 0.7, up to `--tool-retries` times;
the text before it is kept. While a tool call is being generated, streaming clients receive
`tool_call_progress` chunks with the byte count instead of partial text.

Qwen3.8 models sometimes write a URL of the fetch proxy Alibaba used in their training environment
(`https://routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com/proxy_temp_file/production/...` with an
invented signature) instead of the URL they mean; a client that runs such a call contacts Alibaba Cloud.
A tool call containing `routify-file-proxy`, `routify.alibaba-inc` or `proxy_temp_file/production` is
treated as invalid and regenerated at least four times (more if `--tool-retries` is higher); if every
attempt produces one, the calls are dropped and only the text before them is returned.
`/metrics` counts them (`quench6k_proxy_tool_calls_total`, `quench6k_proxy_tool_calls_dropped_total`).
This only covers calls this server generates: block the domain at the client's egress as well.

## Context cache

- The GPU holds the current conversation of each slot plus recurrent-state snapshots at turn
  boundaries and at intervals inside long prompts, so a follow-up turn or an edited prompt reuses
  the longest cached prefix.
- A request starts on the free slot that holds the most of its prompt, or else on the one holding the
  shortest conversation, so conversations running side by side each keep their own slot.
- When device memory runs out, it is taken from the slots without a running request, least recently
  used first: memory past what a slot holds, then periodic snapshots, then a slot's whole conversation
  (stored first, so the next request of that conversation loads it from the store).
- When a request would overwrite a different conversation, that conversation's state is stored: copied
  to host memory and, with `--cache-dir`, written to disk by a bounded background writer, after which
  the process frees its copy. Loading a stored context maps its file, so recently used contexts stay in
  the kernel's page cache, which the system manages and reclaims under memory pressure; the process
  pins no host memory for them. Contexts waiting to be written count toward `--cache-host-gib`; if the
  writer cannot keep up, storing waits for it rather than growing an unbounded queue. Shutdown drains
  pending writes. Without `--cache-dir`, stored contexts stay in host memory up to `--cache-host-gib`.
- Keep `--cache-dir` on a filesystem without transparent compression (as for the PLE table, above):
  every load of a context not in the page cache would decompress it.
- The disk tier keeps within `--cache-disk-gib` and `--cache-max-age-days` by deleting the least
  recently used contexts first (a file's modification time is its last use; reusing a context renews
  it). Files written for another model configuration count toward the limit and go first.
- Stored contexts are keyed by their tokens (images by content) and are valid only for the model
  configuration that wrote them. Each load checks the config, KV format, and the name, size and
  modification time of the loaded weight files, including indexed shards, symlink targets, overlay
  bases and DFlash weights. Adapter and steering pack contents also contribute to the cache key.
  A change to a pack invalidates the whole served model's disk cache, including its base variant.

Cache operations taking at least 100 ms log allocation, transfer, disk-read/write or writer-wait
timings. `QUENCH6K_TIMING=1` also logs shorter operations. Pinned-memory allocation and cache restores
still run synchronously; background disk writes can overlap decoding.

## Steering and capture

A steering pack (`ninfer.steering/1`) removes directions from the attention-input activations:
y = x − a · Σₖ (x · dₖ) dₖ. With `--steering`, the server offers two models: `--name` (unsteered) and
`--steered-name` (strength `--strength`); a request can set its own strength. Strength 0 is
bit-identical to no pack.

## Adapters

`--adapter DIR` loads a PEFT LoRA directory next to the model; the server offers `--name` (the base
model) and `--adapted-name` (with the adapter), and every request runs at its model's scale (0 for the
base, which is then bit-identical to a server without the adapter), so both share one copy of the
weights and decode together in the same batched steps. `chat`, `score`, `spec-check` and
`batch-check --adapter DIR` (odd sequences adapted, mixed with base ones) take one as well.

- **Rank 1 on the output projections** (Flash-Next): `linear_attn.out_proj` and `self_attn.o_proj` of
  any layers; each adds `b (a · x)` to its projection's output, e.g. jeffpeng3's
  [heretic adapter](https://huggingface.co/jeffpeng3/Swift-1.5-Qwen3.8-Flash-Next-heretic-adapter).
- **Projections** (abliterations): an adapter of rank 1 or 2 whose modules on a layer all have the same
  `lora_B = c B` (B orthonormal) and `lora_A = Bᵀ W`, on every residual writer of the layer: the output
  projection, `mlp.shared_expert.down_proj` and the fused routed experts' `mlp.experts.down_proj`
  (PEFT `target_parameters`; `lora_B` column `j · experts + e` and `lora_A` row `e · r + j` are expert e's
  factor j). Then `W' = W + c B Bᵀ W` for each writer, so the layer's attention output and its MoE
  output (routed and shared experts summed) become `y + c B (Bᵀ y)`, which the engine applies where
  they enter the residual: two dot products and an update per token and block. The loader checks the
  structure (equal `lora_B` everywhere, orthonormal columns, the output projection's `lora_A` against
  the loaded weights, which also fixes the sign of c) and refuses an adapter that is not of this form.
  For OpenUncensored's
  [Qwen4-35B-A3B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA)
  (rank 2, c = −1.5, layers 8 to 33) the projection reproduces the LoRA on the BF16 projections to
  within 4·10⁻⁷ of the edit. The adapter is applied as the edit it encodes, not as its PEFT delta: its
  expert `lora_A` were computed from Qwen's BF16 experts, which RadixArk's checkpoint stores in NVFP4, so
  the delta would be 9% off the edit on the experts the engine runs; the projection edits those exactly.
  It costs 4-6% of decode speed and 1.5% of prefill (two small kernels per edited layer).
- **Abliteration edit files** (Mistral 5): `abliteration_edit.safetensors` as OpenUncensored publishes it
  beside an edited checkpoint, e.g.
  [NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored):
  per block an orthonormal basis `B.<block>` [3072, r] and strengths `s.<block>` [r], with
  `W' = W − B diag(s) Bᵀ W` on every residual writer of the block (the file's metadata must state this
  form). `--adapter` takes the file or its directory and serves the edited model without its 63 GB of
  edited weights: each writer's output y becomes `y − B diag(s) (Bᵀ y)` before the residual write mixes
  it into the three streams, which is the same as running the edited weights (the edit is exact, not
  rounded into the FP8 grid as in the published weights). A block's residual writers are its mixer's
  `attention.wo` (gated DeltaProduct or sparse attention), and its FFN's: the MoE's shared expert
  `shared_experts.w2` and `routed_expert_up_proj` (the routed experts reach the streams only through it),
  whose outputs one write adds, so one projection of the sum edits both, or a dense FFN's `w2`. Blocks
  are counted by the mixers of `hybrid_layer_pattern`, as in the file (its block 8 is checkpoint layer
  14). The MTP layer is not edited; under the adapted name it drafts from the edited trunk's hidden
  states, and drafted decoding stays token-identical to plain decoding. The loader refuses a file with
  other tensors, another width, blocks out of range, a basis that is not orthonormal (to 1e-5) or
  strengths that are not finite. `mistral5 score`, `generate`, `mtp-check` and `batch-check --adapter
  FILE` take one too (`batch-check`: odd sequences adapted); `QUENCH6K_M5_DUMP_OVERLAY=DIR` dumps the
  writers' inputs and outputs around the projection for `tools/ref/mistral5_overlay_check.py`, which
  compares them with explicitly edited weights.
  Measured on [this edit](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (rank 3,
  s = 1.15, blocks 8 to 35): the overlay's output matches the explicitly edited weights to the GEMMs' own
  rounding (relative 4·10⁻⁶ to 7·10⁻⁶, the same as the unedited output against FP64); drift on harmless
  prompts 0.034 nats per token (top-32 KL over the first 32 tokens of 20 prompts; OpenUncensored report
  0.031 for their v1 edit). The adapted model costs about 3.5% of plain decode speed (50 small kernels per
  step) and 1 to 2% of prefill; the base name runs at full speed beside it (steps of base sequences alone
  launch nothing). With MTP drafts it decodes 4 to 19% slower than the base model on our prompts, mostly
  because the MTP layer, trained for the unedited model, has fewer of its drafts accepted.
- **Abliteration edit files** (Muse Glimmer): OpenUncensored's per-writer layout, e.g.
  [Muse-Glimmer-1.5-30B-Uncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored):
  per layer and writer a unit vector `V.layers.<i>.<attn|mlp>.V` [6656, 1] and its strength `.s`, with
  `W' = (I - s V Vᵀ) W` on the layer's `o_proj` or `down_proj` (the metadata must state this form). Muse
  Glimmer's sandwich norms take each writer's output before it reaches the residual, so the engine applies
  `y - s V (Vᵀ y)` to the projection's output before its post-attention or post-feedforward norm, which is the
  same as running the edited weights; one per-row kernel per edited writer, its scales looked up per sequence,
  so CUDA graphs replay any mix of base and adapted sequences. The file's other tensors are informational and
  only checked: `direction` and `layers.<i>.B` (the refusal direction r, unit), `layers.<i>.s` (the layer's
  strength, equal to its writers' s) and `gain.<i>.<attn|mlp>` (the writer's post-norm gain 1 + w); each V must
  lie along gain ⊙ r (V was made as (1 + w) ⊙ r, normalized, so that the projection removes r from what the
  writer adds after its norm). The loader refuses other tensors, another width, layers out of range, a V that
  is not of unit norm (to 1e-5), strengths that are not finite and informational tensors that disagree.
  `QUENCH6K_MUSE_DUMP_OVERLAY=DIR` dumps the writers' inputs and outputs around the projection for
  `tools/ref/muse_overlay_check.py`. Measured on that edit (s = 1, layers 0 to 51, both writers): the overlay's
  output matches the explicitly edited weights in FP64 to the GEMMs' own rounding (attention 3.5·10⁻⁶ to
  6.6·10⁻⁶ relative, MLP 2.0·10⁻⁵ to 3.6·10⁻⁵ with BF16 activations, each equal to the unedited output's
  error), and the component along V left is below 4·10⁻⁷; the base name gives the same bits as a server without
  the edit, and `batch-check` gives every sequence, base or adapted, the same bits alone, batched, in
  verification steps and in any prefill chunks. Drift on harmless prompts: 0.046 nats per token (top-32 KL
  over the first 32 tokens of 20 prompts at reasoning effort low, median 0.003; OpenUncensored report 0.017 over
  50 prompts), nearly all of it on the reasoning note's policy check ("No policy issue", "No disallowed
  content"), which the edit's direction was read from. Of six mild refusal-prone but legitimate prompts the base
  model refused one (lock picking), the edited none. Cost: an adapted sequence decodes 6% slower alone (85 to 80
  tokens/s at 128 positions, 80 to 75 at 8192) and 5 to 6% slower with 8 sequences, and prefills 1 to 2%
  slower; with the edit loaded, base sequences run at the speed of a server without it.

A capture request writes `<name>.safetensors` to `--capture-dir`: per-layer activations and the top-20
log-probabilities at the last prompt token and at the last generated token, with the request as JSON
metadata. Capture requests use plain decoding.

## Inspection

`/inspect` is a page for asking why the model predicts a token; `POST /v1/inspect` is its API. It
takes `messages` (rendered with the generation prompt) or a raw `prompt`, an optional `target` (a token
id or text; default: the most likely next token), an optional `contrast` token (then everything splits
logit(target) − logit(contrast), e.g. why the model prefers one token over another) and `model` (the
variant). The answer splits the target's logit at the prompt's last token into what wrote it: the embedding, the PLE injection, each
layer's mixer (gated DeltaNet or attention) and MoE output, each routed expert and the shared expert,
and every expert neuron (an intermediate unit: activation times routing weight times its
down-projection column). The residual is a plain sum of these parts, each written into the four streams
with its injection weights, and the final mixer is linear in the residual once its gates and the
streams' RMS factors are held at the values this prompt gave, so the split is exact; the report shows
the checks (the residual rebuilt from its parts, the neurons' share of their experts). These are direct
effects: what a part changes through later layers is credited to those layers. For the largest parts
it also lists the tokens their outputs push up and down, and for each layer the experts the router
ranked next.

An inspection runs between steps on a free slot: the prompt is prefilled (cached prefixes reused, so
asking about another target of the same prompt is quick), then its last token runs as a single-token
step with activation capture. Image prompts are not supported. With `"edits_at": "last"`, an
inspection's edits apply to the inspected token only: the prefix comes from the unedited model's cache
(so a sweep over many edits of one long prompt costs about a second each), and the slot's state is
dropped afterwards.

### Edits

Any request (chat, completion or inspection) can carry model edits as `"edits"`, a list of:

| Edit | |
|---|---|
| `{"layer": L, "expert": E, "unit": U, "scale": S, "add": A}` | A routed expert's neuron: activation × S + A (defaults 1 and 0), wherever a token routes to the expert |
| `{"layer": L, "shared": true, "unit": U, ...}` | The same for the shared expert's neuron |
| `{"layer": L, "expert": E, "ban": true}` | The router never picks the expert |
| `{"layer": L, "expert": E, "router_bias": B}` | Adds B to the expert's router logit |

Scale 0 switches a neuron off, −1 flips it, and `add` pushes it. A request with edits decodes alone
and without speculation (one eager step per token), so it never affects other requests; its cached
states are kept apart by the edit set and reused only by requests with the same edits. An edit that
changes nothing (scale 1) gives the same output as no edit. The inspector page adds edits from its
neuron and expert rows, shows the prediction before and after, and compares greedy continuations.

### Neuron atlas

`/atlas` builds atlases: the model runs over a corpus while every expert neuron's activations are
recorded on the GPU (the sum of |activation|, the strongest activation with its token, and how often
each expert is routed). The corpus is an uploaded text, a file under `--atlas-dir` (the only way to
name server files), or text the model writes about a topic (`samples` texts of up to `max_tokens`, at
temperature 1). Scans run in 2048-token segments taking turns with running requests, like prefill.

| Endpoint | |
|---|---|
| `POST /v1/atlas` | `{"name", "topic", "samples", "max_tokens"}`, `{"name", "text"}` or `{"name", "file"}`; `"model"` picks the variant |
| `GET /v1/atlas`, `DELETE /v1/atlas/{name}` | List (with progress), delete |
| `GET /v1/atlas/{name}/neurons?base=&by=mean\|peak&layer=&limit=` | Neurons by mean \|activation\| per token or by peak, minus a baseline atlas's; each with its strongest example in context |
| `GET /v1/atlas/{name}/experts?base=` | Experts by routing rate, minus the baseline's |
| `POST /v1/lens` | `{"neurons": [{"layer", "expert" or "shared": true, "unit"}]}`: tokens each neuron's output raises and lowers |

A baseline atlas of ordinary text (the model writing about anything) turns "fires often" into "fires on
this topic". Atlases live in memory (at most 6, about 190 MB each). The page sends neurons and experts to
the inspector's edits.

## Environment variables

| Variable | |
|---|---|
| `QUENCH6K_TRACE=FILE` | Appends each request's prompt token IDs and generated tokens to FILE (JSON lines) |
| `QUENCH6K_TIMING=1` | Logs chat-template rendering and tokenization times |
| `QUENCH6K_SPLIT_CHECK=LEN[,LEN...]` | `serve` with a slot model: instead of serving, prefills pseudo-random prompts of these lengths in whole chunks and then in pieces cut inside the chunks as the scheduler cuts them (several sizes, one random per call), and checks that the last logits, the state's checksums and `QUENCH6K_SPLIT_CHECK_GEN` (16) greedy tokens are the same; exits 0 when they all are |
| `QUENCH6K_BUSY_SAVE_SECS=S` | Slot models in the server: how long a changed idle context waits while other requests run before it is saved (default 60) |
| `QUENCH6K_SLOT_CHECKSUMS=1` | Mistral 5, Muse Glimmer, Nemotron-H in the server: logs checksums of each prompt's last logits and of the state after its prefill (`checksums:` lines), to compare a re-sent, restored or fresh prompt bit for bit |
| `QUENCH6K_SAMPLED_DRAFTS=P` | Sampled requests draw drafts at P% of the temperature (default 100; 0: greedy drafts) |
| `QUENCH6K_PLE_WARM_THREADS=N` | Threads that read embedding rows ahead of prefill (default 64) |
| `QUENCH6K_HY4_FP8=LIST` | Hy4-flash: BF16 projections quantized to FP8 at load, as name fragments (`all`, `none`; default `shared_experts,routed_expert,lm_head`) |
| `QUENCH6K_HY4_ENGRAM_PRELOAD=1` | Hy4-flash: read the Engram tables into the page cache at load |
| `QUENCH6K_HY4_GRAPHS=0` | Hy4-flash: run small steps eagerly instead of as CUDA graphs |
| `QUENCH6K_HY4_DFLY=0` | Hy4-flash: do not load the DFly2 drafter (the server then drafts by prompt lookup) |
| `QUENCH6K_HY4_DRAFTS=N` | Hy4-flash, `quench6k hy4 ... --dfly`: verify N drafts per step instead of choosing the count |
| `QUENCH6K_HY4_W4A4=1` | Hy4-flash: prefill experts with NVFP4 activations on the FP4 tensor cores (faster; fails the gate) |
| `QUENCH6K_HY4_DUMP=DIR`, `QUENCH6K_HY4_TIMING=1` | Hy4-flash debugging: per-layer hidden states, per-step host timings |
| `QUENCH6K_INK_INT8=LIST` | Inkling 2: BF16 projections quantized to INT8 (a scale per 64 weights) at load, as name fragments (`all`, `none`; default the layers' and the drafter's attention and MLP projections) |
| `QUENCH6K_INK_FP8=LIST` | Inkling 2: BF16 projections quantized to FP8 at load, as name fragments (`all`, `none`; default `model.llm.unembed`, the LM head) |
| `QUENCH6K_INK_FP4_TC=1`, `QUENCH6K_INK_FP4_TERMS=N` | Inkling 2: prefill experts of the NVFP4 layers with NVFP4 activations of N terms (default 2; 3 for the experts' input) on the FP4 tensor cores (faster; fails the gate) |
| `QUENCH6K_INK_SKINNY=N` | Inkling 2: small steps of N or more tokens run the INT8 projections as a tensor-core GEMM (default 1: every step, so a token's result never depends on the step's width; 0: the GEMV) |
| `QUENCH6K_INK_MARKOV_CAND=N` | Inkling 2: the drafter's Markov head picks among each 256-token block's N best tokens (default 4; 0: the whole vocabulary) |
| `QUENCH6K_INK_PREFETCH=0`, `QUENCH6K_INK_CLUSTER=0` | Inkling 2: small steps without the L2 prefetch of the next visit's weights / without the 8-block cluster residual mixture |
| `QUENCH6K_INK_GUESS=0`, `QUENCH6K_INK_GUESS_K=k1,k2,..` | Inkling 2: steps of up to 4 tokens without the guessed experts (the next visit's router on this visit's MLP input; the best guesses' gate/up weights requested into L2 after the next visit's output projection) / the guesses per row for steps of 1, 2, .. tokens (default 3,2,2,1) |
| `QUENCH6K_INK_GRAPHS=0` | Inkling 2: run small steps and the drafter eagerly instead of as CUDA graphs |
| `QUENCH6K_INK_EXPERT_GROUPS=N` | Inkling 2: small steps of N or more rows (default 16; 0: never) run the routed experts in groups of up to 4 pairs of the same expert (each expert's rows read and decoded once per group; the same bits as per pair) |
| `QUENCH6K_INK_DRAFT=0` | Inkling 2: do not load the DSpark drafter (the server then drafts by prompt lookup) |
| `QUENCH6K_INK_DRAFTS=N` | Inkling 2, `quench6k inkling ... --draft`: verify N drafts per step instead of choosing the count |
| `QUENCH6K_INK_DUMP=DIR`, `QUENCH6K_INK_DUMP_DRAFT=DIR`, `QUENCH6K_INK_TIMING=1` | Inkling 2 debugging: the stream after each layer visit, the drafter's inputs and outputs, per-step timings |
| `QUENCH6K_INK_PROFILE_STEPS=N`, `QUENCH6K_INK_PROFILE_WIDTH=W`, `QUENCH6K_INK_CONF_LOG=FILE` | Inkling 2 profiling (`inkling bench`): N decode steps of W tokens in a profiler capture range; (`inkling generate --draft`) each judged draft's position, stated probability and outcome |
| `QUENCH6K_NEM_INT8=LIST` | Nemotron-H: BF16 projections quantized to INT8 (a scale per 64 weights) at load, as name fragments (`all`, the default, or `none`; the routers stay BF16) |
| `QUENCH6K_NEM_MTP=0` | Nemotron-H: do not load the MTP layer (no drafts) |
| `QUENCH6K_NEM_DRAFTS=N` | Nemotron-H server: most MTP drafts per pass (default 4, at most 7) |
| `QUENCH6K_NEM_MTP_H=pre` | Nemotron-H: feed the MTP layer the last layer's output instead of the final norm's (lower acceptance) |
| `QUENCH6K_NEM_GRAPHS=0` | Nemotron-H: run small steps and MTP passes eagerly instead of as CUDA graphs |
| `QUENCH6K_NEM_TRUNCATE_THINKING=1` | Nemotron-H: the chat template drops earlier turns' reasoning (`truncate_history_thinking`) |
| `QUENCH6K_NEM_PREFILL_MAX=N` | Nemotron-H server: at most N tokens per prefill call (whole 2048-token chunks; default 8192) |
| `QUENCH6K_NEM_MAXT=N` | Nemotron-H `bench`: the workspace's step size (a multiple of 2048; default 2048) |
| `QUENCH6K_NEM_AB=SETS`, `QUENCH6K_NEM_AB_ROUNDS=N`, `QUENCH6K_NEM_AB_PREFILL=1`, `QUENCH6K_NEM_ATTN_PF=N` | Nemotron-H `bench`: settings compared in one process (see [Nemotron 3 Super](#nemotron-3-super--munin-20)); with the attention prefetch feature on, N key tiles ahead (default 3) |
| `QUENCH6K_NEM_DUMP=DIR`, `QUENCH6K_NEM_LOG_PREFILL=1`, `QUENCH6K_NEM_PROFILE=1\|decode` | Nemotron-H debugging: hidden states after each layer; the server logs each prefill call's tokens and position; `bench` puts its prefills (or decode steps 9 on) in a profiler capture range |
| `QUENCH6K_NEM_VC_DUMP=DIR`, `QUENCH6K_NEM_VC_BISECT=1` | Nemotron-H `batch-check --verify`: the first step's per-layer states alone and batched; the first batched step again with a device wait before each kind of launch in turn |
| `QUENCH6K_NEM_TIME_ROWS=N` | Nemotron-H kernel tests (`time_experts`, `time_dense`): the prefill rows timed |
| `QUENCH6K_M5_CHUNK=N` | Mistral 5 server: tokens per prefill step (default 8192; the workspace takes about 0.65 GiB per 1024) |
| `QUENCH6K_M5_DRAFTS=N` | Mistral 5 server: most MTP drafts per pass (default 2, at most 3) |
| `QUENCH6K_M5_STOP_CONF=P` | Mistral 5: no further draft once the drafts' stated probabilities multiply below P (default 0.7) |
| `QUENCH6K_M5_MTP=0` | Mistral 5: do not load the MTP layer (no drafts) |
| `QUENCH6K_M5_DRAFT_HEAD=full\|bf16\|mx` | Mistral 5: the head MTP drafts use: the full head, or a copy of the draft vocabulary's rows in BF16 or MXFP8 (default `mx`; drafted output is the same either way) |
| `QUENCH6K_M5_DRAFT_VOCAB=N\|all` | Mistral 5: rows of the draft head: the N most frequent token ids (a multiple of 8192 up to 65536; default 65536) or every token |
| `QUENCH6K_M5_B12=0` | Mistral 5: keep the mixers' projections and the head BF16 instead of B12 (lossless 12-bit; the same results, 1.13 GiB more) |
| `QUENCH6K_M5_NV=0` | Mistral 5: steps of up to 64 rows run every projection on the skinny GEMM (tensor cores) instead of the narrow GEMV (A/B timing; other rounding) |
| `QUENCH6K_M5_ACT=bf16`, `QUENCH6K_M5_HEAD=bf16` | Mistral 5: projection inputs (the head's) rounded to BF16 instead of split into hi + lo |
| `QUENCH6K_M5_PREFETCH=0` | Disable L2 prefetch of the next GDP input projection in Mistral 5 single-row graphs |
| `QUENCH6K_M5_GRAPHS=0` | Mistral 5: run single-sequence steps and MTP passes eagerly instead of as CUDA graphs |
| `QUENCH6K_M5_FUSE=0`, `QUENCH6K_M5_OVERLAP=0\|1`, `QUENCH6K_M5_GDP_SEQ=0`, `QUENCH6K_M5_IS_ROWS=0`, `QUENCH6K_M5_SEL_CLUSTER=0` | Mistral 5 A/B timing: separate kernels instead of the fused ones, short steps on one stream (`0`) or with only the shared expert beside the routed experts (`1`), other kernel shapes (the same bits) |
| `QUENCH6K_M5_DUMP_OVERLAY=DIR` | Mistral 5 with `--adapter`: dump each edited block's writer inputs and outputs around the projection (eager single-sequence steps) for `tools/ref/mistral5_overlay_check.py` |
| `QUENCH6K_MUSE_DRAFT_GRAPHS=0` | Muse Glimmer drafter: drafting rounds eagerly instead of as CUDA graphs (the same bits) |
| `QUENCH6K_MUSE_VERIFY_RPC=1\|2\|4` | Muse Glimmer: rows of a sequence per CTA in the global layers' verification attention at every context (default: 4 from 48K positions, else 1; the same bits) |
| `QUENCH6K_MUSE_DF_CFG=N` | Muse Glimmer drafter: the W4A16 GEMV variant of its projections (benches; the same bits) |
| `QUENCH6K_MUSE_DUMP_OVERLAY=DIR` | Muse Glimmer with `--adapter`: dump each edited writer's input and its output around the projection (eager single-sequence steps; the MLP's input with `--mlp bf16` only) for `tools/ref/muse_overlay_check.py` |
| `QUENCH6K_ADAPTER_SCALE=X` | Checks with `--adapter` (`chat`, `score`, `mistral5` and `muse` commands): run the sequences at this adapter scale instead of 1 (0: the base model with the adapter loaded) |
| `QUENCH6K_M5_PROFILE=1`, `QUENCH6K_M5_KNOCKOUT=OPS`, `QUENCH6K_M5_LOG_PREFILL=1` | Mistral 5 debugging: per-op host timing (synchronizes every op), op groups skipped (timing only: wrong output), the server logs each prefill call |
| `QUENCH6K_PDL=0` | Launch kernels without programmatic dependent launch (checks whether a result depends on PDL ordering) |
