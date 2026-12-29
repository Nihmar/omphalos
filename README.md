# omphalos

A from-scratch inference engine for one GPU: `Qwen3.8-27B` (GSQ-RCO IQ3_S
GGUF), and two mixture-of-experts models, `Ornith-1.5-35B-A3B` (qwen35moe,
Q4_K_M / Q2_K_L GGUF; see [The second model](#the-second-model)) and
`Qwen4-35B-A3B` (qwen4exp, UD-Q4_K_M / UD-Q3_K_XL GGUF; see
[The third model](#the-third-model)), on an AMD Radeon RX 9060 XT 16 GB
(RDNA4, `gfx1200`, ROCm/HIP). The priorities, in order: VRAM, decode speed,
prefill speed. The weights stay bit-exact with the GGUF (lossless re-layouts
only).

- [PLAN.md](PLAN.md): the design and its rationale, the milestones, and the
  measured status;
- [AGENTS.md](AGENTS.md): how work is done here, plus every build, run and
  check command (Entry points);
- [docs/technical-report.md](docs/technical-report.md): the kernels, layouts
  and measurements, with the math;
- [docs/roadmap.md](docs/roadmap.md): the measured status at short and long
  context and the planned performance work, one issue per item;
- [tools/README.md](tools/README.md): the Python tooling and validation
  scripts.

## What it does

| | |
|---|---|
| Decode | fused dequant + dot GEMVs on load-time repacked weights; every decode drafts 3 tokens per step with the model's own MTP head, 7 with the DFlash2 drafter (`--dflash`, #245) or up to 15 from an n-gram lookup when the context repeats (#199), and verifies them in one pass: greedy output bit-identical to plain greedy, sampled output with plain sampling's distribution (speculative sampling, #197) |
| Prefill | fused dequant + WMMA GEMM, WMMA flash attention, token-parallel delta net |
| KV cache | V in Q4; K in Q4 on the 8 least sensitive of the 16 attention layers and Q8 on the rest (#175); the last 512 tokens exact in an FP16 ring. Qwen4's sparse indexer pools a key per 4 positions and masks attention to the best 512 blocks of each query (#573; the kernels read the whole cache and mask, the sparse read is the next step) |
| Text | the GGUF's byte-level BPE tokenizer and its chat template (thinking, reasoning effort, tool calls), reimplemented in C++ and checked against llama.cpp and jinja2 |
| Sampling | greedy, or temperature / top-k / top-p / min-p with a seed; both decode speculatively, the sampled one with plain sampling's distribution (speculative sampling, #197) |
| Cache reuse | a prompt that extends the cached sequence prefills only its new tokens; checkpoints in host RAM let a retried answer or an edited history resume from an earlier point; a prompt that leaves the cached sequence saves its whole conversation in host RAM (`--kv-ram`, default 8 GiB) and returns to it with an upload |
| Vision | images encoded on the CPU by llama.cpp's mtmd (no VRAM), fed as embeddings with M-RoPE positions |
| Interfaces | `omph-generate` (CLI), `omph-server` (OpenAI-compatible HTTP), `libomphalos.so` with a C ABI (`engine/include/omphalos.h`), `tools/omph_tui.py` (a terminal UI around the server) |

## Measured on this card

Every figure is on the RX 9060 XT, CachyOS, desktop session active; the
conditions and the raw rows are in `bench/results/`.

### Decode and prefill

| path | rate (t/s) | conditions |
|---|---:|---|
| decode, plain, K8/V4 | 22.5-24.4 | 40.9-44.4 ms/token at 0-32k (llama.cpp: 16.7-20.6 t/s) |
| decode, speculative greedy, MTP k = 3 | 40-52 | 19-25 ms/token, depending on the text |
| decode, speculative greedy, DFlash2 + n-gram (#245) | 79-265 | code, quotes and edits; 46 t/s on prose |
| decode, sampled, temperature 0.6, code | 54 | 18.5 ms/token, against 44.4 without speculation |
| prefill, K8/V4, fresh prompt | 913-1031 | 512-32k tokens (llama.cpp: 544-634 t/s) |

### VRAM and the context it allows

Device total, the desktop included.

| KV + drafter | context | prompt | VRAM after load (GiB) | VRAM peak (GiB) | prefill (t/s) | decode (t/s) |
|---|---:|---:|---:|---:|---:|---:|
| the default mix, MTP | 8k | — | 12.0 | | | |
| the default mix, none | 8k | — | 11.7 | | | |
| K4/V4, DFlash2 | 128k | 99,639 | | 15.0 | 658 | 53.1 |
| K4/V4, MTP | 128k | 99,639 | | 14.4 | 655 | 54.9 |
| K4/V4, none | 128k | 99,639 | | 13.6 | 660 | 19.9 |
| K4/V4, MTP | 196k | 195,584 | | 15.3 | 511 | 67 |
| K4/V4, MTP | 205k | 203,776 | | 15.5 | 500 | 37 |
| K4/V4, MTP | 217k | 216,064 | | 15.7 | 483 | 22 |

The 128k rows peak over their prompt and the decode; the 8k ones are an empty
context. 196k is the comfortably usable maximum: 205k and 217k load, but the
decode falls to 37 and 22 t/s as the driver starts evicting the desktop. A
190k needle-in-a-haystack finds 4 of 4 needles (#237,
[bench/results/max-context-237.txt](bench/results/max-context-237.txt)).

### A long reasoning task (#229)

An animated SVG, 15-65k tokens of thinking, 64K context
([bench/results/pelican-229](bench/results/pelican-229/README.md)):

| engine | drafter | temperature | decode (t/s) | peak VRAM (GiB) |
|---|---|---:|---:|---:|
| omphalos | MTP | 0 | 60.7 | 13.5 |
| omphalos | MTP | 1 | 47.0 | 13.5 |
| omphalos | DFlash2 | 0 | 77.5 | 13.9 |
| omphalos | DFlash2 | 1 | 47.3 | 13.9 |
| llama.cpp | MTP | 0 | 30.1 | 15.0 |
| llama.cpp | MTP | 1 | 27.4 | 15.1 |

The greedy output is byte-identical to plain greedy over 34k tokens.

### Load and images

| | |
|---|---|
| model load | <1 s from the `.omph` in the page cache: a 3-token run takes 0.89 s |
| an image (640x488, 300 tokens) | 2.8 s encoded on the CPU, overlapping the prefill of the text before it; the first token comes 22-41 % sooner (#180) |

## Measured against llama.cpp (K8/V4)

The definitive comparison of 2026-10-14 (engine `main` 9175738, [PR #486](https://github.com/Nihmar/omphalos/pull/486)):
K Q8 + V Q4 on **every** layer (omphalos `OMPH_KV_K4_LAYERS=none`, llama.cpp
`-ctk q8_0 -ctv q4_0`), greedy, context 32768, desktop session active. omphalos is the median
of 5 fresh runs, llama.cpp `llama-bench -r 5` (3 for the two longest prompts); the scenario
cells are one run each through the two servers. The full tables, the raw JSONLs and the
conditions are in [bench/results/speeds-k8v4-396.txt](bench/results/speeds-k8v4-396.txt).

llama.cpp is the pin's **RX 9060 XT overlay** (`f19c20f9`, `bench/llama.cpp.pin`): the upstream
pin build (d8123504) was built without the `q8_0-q4_0` flash-attention kernel, converts K and V
to f16 instead and loses 15 % of tg at 32k (its cells are in the same result file).

Prefill of a fresh prompt, t/s, by prompt length:

| engine | 512 | 4k | 16k | 32k |
|---|---:|---:|---:|---:|
| omphalos | 961 | 1031 | 981 | 913 |
| llama.cpp | 634 | 620 | 585 | 544 |

Prefill of a 512-token chunk, t/s, by the depth of the cache it appends to:

| engine | 0 | 4k | 16k | 32k |
|---|---:|---:|---:|---:|
| omphalos | 1051 | 1013 | 905 | 793 |
| llama.cpp | 634 | 593 | 527 | 461 |

Decode, tg128, t/s, by depth:

| engine | ~0 | 4k | 16k | 32k |
|---|---:|---:|---:|---:|
| omphalos | 24.4 | 24.0 | 23.4 | 22.5 |
| llama.cpp | 20.6 | 20.1 | 18.6 | 16.7 |

omphalos is ahead in every cell. At depth 0 the chunk prefills a fresh cache,
which is llama.cpp's `llama-bench pp512`, the run in the first table.

Speculative decoding on the #262 scenarios: t/s, one run per cell, greedy, the
same three texts (prose / edit-cc / edit-py) through both servers.

| spec | n-gram | engine | prose | edit-cc | edit-py |
|---|:---:|---|---:|---:|---:|
| plain | off | omphalos | 24.1 | 24.0 | 23.9 |
| plain | off | llama.cpp | 20.5 | 20.0 | 19.8 |
| plain | on | omphalos | 24.2 | 24.1 | 23.9 |
| plain | on | llama.cpp | 20.6 | 175.4 | 117.2 |
| MTP | off | omphalos | 43.3 | 78.5 | 75.7 |
| MTP | off | llama.cpp | 23.2 | 40.2 | 39.0 |
| MTP | on | omphalos | 43.0 | 266.5 | 229.1 |
| MTP | on | llama.cpp | 23.3 | 200.0 | 109.4 |
| DFlash2 | off | omphalos | 42.9 | 134.9 | 93.4 |
| DFlash2 | off | llama.cpp | 20.0 | 49.8 | 38.4 |
| DFlash2 | on | omphalos | 43.3 | 258.9 | 244.0 |
| DFlash2 | on | llama.cpp | 20.1 | 205.7 | 160.1 |

llama.cpp's DFlash2 is at parity with its own plain decode on prose (20.0
against 20.5 t/s).

### Measured, not adopted

The 2026-10-14 experiments, each closed in its issue with the numbers on disk (PLAN.md §17);
they are the answers for anyone about to try the same thing.

| idea | verdict | result |
|---|---|---|
| verification row budget by context ([#478](https://github.com/Nihmar/omphalos/issues/478)) | the keep EMA already self-calibrates; a 16-row cap pays at 31k and 63k | [verify-row-budget-478.txt](bench/results/verify-row-budget-478.txt) |
| 16-row verification in one attention call ([#479](https://github.com/Nihmar/omphalos/issues/479)) | 256 VGPRs and 170 spills at NRT=6: 2.3x slower than two 8-row calls; two streams share L2 for <=5 % | [verify-16-attn-479.txt](bench/results/verify-16-attn-479.txt) |
| fp8 e4m3 prefill GEMM ([#481](https://github.com/Nihmar/omphalos/issues/481)) | KL 0.0147 and top-1 95.70 % at 32k: ~10x the KV budget | [fp8-gate-481.txt](bench/results/fp8-gate-481.txt) |
| cross-source draft tree ([#482](https://github.com/Nihmar/omphalos/issues/482)) | the n-gram and the drafter disagree on 6.7 % of steps and the n-gram is right 0/12 times | [draft-xcheck-482.txt](bench/results/draft-xcheck-482.txt) |
| FFN activation sparsity ([#483](https://github.com/Nihmar/omphalos/issues/483)) | no block below 1e-3 (no exact zeros); a 0.25 %-energy skip is ~1.3 % of a step for ~5 % noise | [ffn-sparsity-483.txt](bench/results/ffn-sparsity-483.txt) |
| decode megakernel ([#484](https://github.com/Nihmar/omphalos/issues/484)) | ~3 ms of device gap per verify step (5.6 %); a graph recovers ~0.3 ms of it | [launch-gap-484.txt](bench/results/launch-gap-484.txt) |

## The second model

`Ornith-1.5-35B-A3B` (qwen35moe: 40 layers, 256 experts of which 8 per token
plus a shared one, an MTP block; #490) runs through the same binaries. Its
weights do not fit the card, so they live in two pools:

| | Q4_K_M |
|---|---:|
| the file | 20.4 GiB |
| the card | 16 GiB |
| each layer, in VRAM | its hottest experts plus 32 LRU slots |
| the rest, pinned in host RAM | ~7.2 GiB at a short context, ~8.7 at 160k reserved |

The slots are pooled across the layers of one expert layout (#512, #550).

```sh
engine/build/omph-convert models/Ornith-1.5-35B-A3B-Q4_K_M.gguf
O=models/Ornith-1.5-35B-A3B-Q4_K_M.omph
# once, optional: the experts' measured use, read at every load (#512) - a few
# varied prompts' worth; without it the experts that stay in VRAM are by id
engine/build/omph-run $O prompt-ids.txt /tmp/x.f32 --last-logits --gemv --generate 400 \
    --gen-out /tmp/g.txt --moe-counts $O.experts
# the server: MTP drafts 1 token per step on this model (#496); a long prompt
# prefills faster with --chunk 1024 (#516)
engine/build/omph-server $O --ctx 131072 --chunk 1024
```

### Measured

Greedy, KV Q4/Q4, desktop active (`bench/results/`). Decode, t/s, two full
runs per cell, the best drafter of each text in bold
([ornith-final-565.txt](bench/results/ornith-final-565.txt)):

| scenario | prompt tokens | plain | MTP | MTP + n-gram |
|---|---:|---:|---:|---:|
| edit-cc | 2,119 | 72.1 / 72.5 | 88.2 / 89.4 | **129.9 / 130.6** |
| edit-py | 4,261 | 71.1 / 70.5 | 87.1 / 87.7 | **127.5 / 128.4** |
| prose | 1,125 | 93.0 / 92.3 | **97.9 / 96.8** | 95.8 / 95.9 |

llama.cpp v0.7.0 on the same file with its own MoE expert cache
(`--moe-cache-mib 13000`; v0.6.0, the pin, has none yet). It writes different
greedy texts, so the n-gram cells are not comparable across engines; the
plain and MTP rates are
([moe-cache-542.txt](bench/results/moe-cache-542.txt)):

| scenario | plain | MTP | MTP + n-gram | n-gram alone |
|---|---:|---:|---:|---:|
| edit-cc | 42.8 | 42.4 | 46.2 | 41.1 |
| edit-py | 40.4 | 48.8 | 136.2 | **142.7** |
| prose | 48.6 | 42.1 | 42.2 | 48.6 |

Prefill: a 2-4k prompt, and one of 128k tokens with 160k of context reserved
([moe-kv-516.txt](bench/results/moe-kv-516.txt),
[moe-budget-chunk-525.txt](bench/results/moe-budget-chunk-525.txt)).

| configuration | a 2-4k prompt | a 128k prompt |
|---|---:|---:|
| omphalos | 1338-1366 t/s | 97.1 s (1350 t/s) |
| omphalos, `--chunk 2048` (#525) | | 80.4 s (1631 t/s) |
| llama.cpp v0.7.0, its MoE expert cache | 527-805 t/s | |
| llama.cpp, no cache | 867-941 t/s | 201 s (651 t/s) |

The speculative blocks read each chosen expert once (#551) and the Q8_0 /
Q5_K matrices are in WMMA tiles like the k-quants (#563,
[tiles-q8-q5k-563.txt](bench/results/tiles-q8-q5k-563.txt)). What a step of
the Q4_K_M costs:

| | ms/token |
|---|---:|
| decode, code prompt | 11.7 |
| a 16-token verification | 3.2 |
| decode, Q2_K_L | ~9.3 |

Against llama.cpp's own CPU reference (`-ngl 0`), Q4_K_M:

| check | result |
|---|---|
| the last token of the 5-token golden prompt | KL 0.0041, top-1 100 % (#497) |
| every position of a 1022-token prompt | KL 0.021-0.023, top-1 93-94 %, NLL 2.167 against 2.178 (moe-router-hi-lo-547.txt) |
| the router's 40,880 picks against an exact f32 router | 0 differ (#547; the f16 input: 59) |
| the per-layer check (`tools/check_gpu_run.py --dump`) | passes, Q4_K_M and Q2_K_L |

## The third model

`Qwen4-35B-A3B` (qwen4exp; #573) runs through the same binaries, and it is the
deepest change the engine has taken: 40 blocks of which 30 are delta-net (GDN)
layers and 10 full attention, 256 experts with 8 per token plus a shared one,
**4-stream hyper-connections** around every block and the final norm/head
instead of a plain residual, a **per-layer embedding table** (PLE) that hashes
3-grams into 10.7 GiB of embeddings the file keeps on disk, and a **sparse
indexer** (QSA) that pools a key per 4 positions and masks each query's
attention to its best 512 blocks. The MTP block is block 40 of the same stack.

Both quants are two-shard GGUFs; the engine reads them by shard.

| | UD-Q4_K_M | UD-Q3_K_XL |
|---|---:|---:|
| the GGUF (2 shards) | 22.04 GiB | 18.03 GiB |
| the `.omph` | 32.77 GiB | 28.76 GiB |
| weights in VRAM | 14.48 GiB | 14.54 GiB |
| experts pinned in host RAM | 9.02 GiB | 4.64 GiB |
| experts resident per layer (of 256) | 165 | 209 |
| VRAM after load, a 12,429-token context | 15,466 MiB | 15,530 MiB |

The `.omph` is bigger than this machine's RAM, so it is read the way the second
model's is: the PLE table never goes to VRAM and is gathered row by row with
`pread` (its pages kept, no 128 KiB readahead per 72-byte row), and every other
weight page is dropped as it is read (#573).

```sh
# the two shards: convert from the first, the second is found next to it
engine/build/omph-convert models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
Q=models/Qwen4-35B-A3B-UD-Q4_K_M.omph
# once, optional: the experts' measured use, as for the second model (#512)
engine/build/omph-run $Q prompt-ids.txt /tmp/x.f32 --last-logits --gemv --generate 400 \
    --gen-out /tmp/g.txt --moe-counts $Q.experts
# the server: the 200k context measured below, the 2048-token chunk it prefills
# fastest with, one MTP draft per step (its own per-model default, #496), and
# small host caches - the experts already pin ~10 GiB of this machine's RAM
engine/build/omph-server $Q --ctx 202752 --chunk 2048 --cache-ram 1024 --kv-ram 4096
```

`tools/omph_tui.py` proposes exactly those options when the model is picked
(#576), so the form, the command preview and the pre-flight follow the file
that is chosen.

### Measured

Greedy, the default KV mix, desktop active. `bench/results/qwen4-speed-578.txt`
has the conditions, every row and what each change of #578 brought (the numbers
before it: `qwen4-launch-576.txt`, `qwen4-context-576.txt`); every decode and
prefill cell is one warm `omph-run`, the 128,000-token and longer rows and the context table
`tools/check_max_context.py` without the n-gram drafts (the page cache is the
caveat at the end).

What a step costs:

| | ms/token | rate |
|---|---:|---:|
| decode, 512-token context | 11.8 | 85 t/s (plain: 15.9) |
| decode, 12,429-token context | 13.7 | 73 t/s (plain: 17.5) |
| decode, 32,768-token context | 13.1-13.8 | 72-76 t/s |
| decode, 128,000-token context | 16.0 | 63 t/s (plain: 20.4) |
| decode, 200,000-token context | 18.0 | 56 t/s (plain: 20.7) |
| decode, 250,000-token context | 18.6 | 54 t/s |
| decode, 500,000-token context | 18.8 | 53 t/s (every draft accepted: a best case) |
| a 512-token prefill | 0.39 s | 1301 t/s, warm file pages |

Prefill of a fresh prompt, by chunk:

| prompt tokens | `--chunk 512` | `--chunk 2048` |
|---|---:|---:|
| 512 | 1301 t/s | |
| 12,429 | 1353 t/s | |
| 32,768 | 1315 t/s | 1954 t/s |
| 128,000 | | 1617 t/s |
| 200,000 | | 1513 t/s |
| 250,000 | | 1444 t/s |
| 500,000 | | 1219 t/s |

The bigger chunk costs activation VRAM - 7 experts per layer leave the card for
host RAM at 32k - and wins on this model: +49 % prefill at 32k, for 0.8 ms/token
of decode.

### The context it allows

The card, the desktop included, greedy, one MTP draft per step
(`tools/check_max_context.py`):

| `--ctx` | prompt + generated | VRAM after load | VRAM peak | GTT peak | prefill | decode |
|---|---:|---:|---:|---:|---:|---:|
| 131,072, `--chunk 2048` | 128,000 + 128 | 15,933 MiB | 15,974 MiB | 232 MiB | 1617 t/s (79 s) | 63 t/s |
| 202,752, `--chunk 2048` | 200,000 + 128 | 15,801 MiB | 15,840 MiB | 336 MiB | 1513 t/s (132 s) | 56 t/s |
| the same, `OMPH_KV_K4=1` | 200,000 + 128 | 15,829 MiB | 15,874 MiB | 338 MiB | 1509 t/s (133 s) | 57 t/s |
| 262,144, `--chunk 2048` | 250,000 + 64 | 15,845 MiB | 15,887 MiB | 338 MiB | 1444 t/s (173 s) | 54 t/s |
| 524,288, `--chunk 2048` | 500,000 + 64 | 15,949 MiB | 15,999 MiB | 262 MiB | 1219 t/s (410 s) | 53 t/s |

**202,752 tokens is the capacity the server is started with**: a 200,000-token
prompt plus its answer fits with 464 MiB of VRAM to spare, and nothing is pushed
to GTT (which does not move from its idle value). The whole 262,144
runs too: a 250,000-token prompt was answered with 417 MiB of VRAM left, 5 % less
prefill and 3 % less decode speed than the 200,000-token one. So does 524,288
(the file declares 1,048,576): the speed is measured there, the quality of the
answers is not.
A cold start reads the file back before it serves one token, which is 71 s here.

### Against llama.cpp

Same card, same file, the reference `8ebee8b` (`llama-bench -ngl 99 -ncmoe 16 -t 6
-p 512 -n 128 -r 3 -fa on`, 16 layers' experts on the CPU - the minimum that
fits 16 GB): **pp512 174.3 +- 84.8 t/s, tg128 30.1 +- 2.6 t/s**. The engine's
experts are pinned host memory the GPU reads over PCIe, so its prefill keeps
using the card (1,353 t/s at 12k against 174 at 512 here) and its decode is
85 t/s at a short context, 56 at 200k.

### Correctness

| check | result |
|---|---|
| last-token logits against llama.cpp `8ebee8b`, UD-Q4_K_M | 5 tokens KL 0.0116 / top-1 100 %; 52 tokens KL 0.0082 / 98.1 %; 12,429 tokens with QSA active KL **0.001103** / 100 % |
| the same, UD-Q3_K_XL | 52 tokens KL 0.0057 / 100 % |
| the tokenizer against `llama-tokenize` | 85 cases x 2 modes, 207,875 tokens, 0 differences |
| the Qwen4 chat template against the GGUF's jinja2 | 27 requests, 0 byte mismatches; 18 token-id comparisons |
| saved conversations and checkpoints (QSA pooled keys, PLE conv history) | restored, identical answers (#573) |
| speculative against plain greedy (`tools/check_spec_identity.py`) | the same text on 7 of 7 prompts, up to 11k tokens (#578) |
| the server (`tools/check_server.py`): reasoning, tool calls and the turn after them, streaming | passes (#578) |

Two notes on those numbers. The MTP drafter is one draft per step on this model
(the engine's per-model default, #496): two drafts measured 13.5 ms against 12.8
at 3k (#578), and before that three 16.9 against 13.5 at a 512-token context and
21.6 against 19.6 at 12k, the opposite of the K = 3 rows in #573 - a verification of 4 rows reads up to 32 experts, and once the card
cannot keep every expert resident those reads dominate. And a **fresh process'
first prompt** pays the file: the `.omph` is 32.8 GiB on a 31 GiB machine and the
weight pages are dropped as they are read, so a 512-token prefill that takes
0.39 s with the pages cached takes 3.7-5.1 s after a long run has pushed them
out. The cells above are warm ones.

## Build

```sh
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release && cmake --build engine/build -j
```

Vision needs llama.cpp's mtmd from a CPU-only llama.cpp build: AGENTS.md
("build with vision") has the commands; then add
`-DOMPH_LLAMA_DIR=<llama.cpp> -DOMPH_LLAMA_LIB=<its build>/bin` to the first
line.

## Use

```sh
# once: the engine loads the .omph file omph-convert writes from the GGUF (#178)
engine/build/omph-convert models/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
M=models/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.omph  # the examples below use $M

# a chat request (OpenAI-style messages) in, streamed text out
echo '{"messages":[{"role":"user","content":"Hi!"}],"add_generation_prompt":true}' |
    engine/build/omph-generate $M --chat --max 256

# an image (with a vision build)
engine/build/omph-generate $M --chat --mmproj models/mmproj-Qwen3.8-27B-BF16.gguf \
    --image photo.jpg < request-with-an-image-item.json

# the OpenAI-compatible server on 127.0.0.1:8080 (every option in "omph-server in full" below)
engine/build/omph-server $M [--mmproj models/mmproj-Qwen3.8-27B-BF16.gguf] [--ctx 8192]

# the other binaries (omph-run, omph-tokenize, the validation and benchmark tools):
# every option is documented in docs/tools.md

# the DFlash2 drafter needs its own .omph too (7 drafts per step, #245)
engine/build/omph-convert models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf

# everything on: a 128K context, DFlash2 drafts, n-gram drafts (the default)
# and images (a vision build); ~15 GiB of VRAM, the desktop included. The KV
# stays on its measured default (K4 on the eight least sensitive attention
# layers, #175); OMPH_KV_K4=1 puts K4 everywhere and saves ~0.4 GB more at
# 106k, at KL 0.0028 against 0.0015 for the mix and 0.0009 for K8 at 16k
# (bench/results/k4-per-layer-175.txt): an experiment, not the default.
OMPH_NGRAM=1 engine/build/omph-server \
    models/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.omph --ctx 131072 --port 7070 \
    --dflash models/Qwen3.8-27B-DFlash2-Q4_K_M.omph \
    --mmproj models/mmproj-Qwen3.8-27B-BF16.gguf
```

`omph-server` serves `/v1/chat/completions` (streamed or not, with
`reasoning_content`, `tool_calls`, stop strings, usage with cached tokens,
images as base64 `data:` URLs), `/v1/completions`, `/v1/models` and
`/health`, one request at a time; existing OpenAI clients work unchanged.
Requests that leave the sampling out are greedy, the fastest path; the
decode is speculative either way (MTP drafts, plus n-gram drafts when the
context repeats; `--dflash` switches to the DFlash2 drafter). Sampling fields
the engine does not implement (`frequency_penalty`, `presence_penalty`,
`repetition_penalty`, `repeat_penalty`, `logit_bias`) are refused with a 400
unless they hold their no-op value (0, 1.0, `{}`) -- never dropped in silence.
The three llama.cpp penalties are implemented (#298): `repeat_penalty`
(`repetition_penalty` is accepted as the vLLM spelling), `frequency_penalty`
and `presence_penalty`, all over the same `repeat_last_n` window of the last
tokens of the sequence (64 by default, `--repeat-last-n`), applied to the raw
logits as llama.cpp's `penalties` sampler does. A special token written
literally in a message's text or in a tool result (`<|im_end|>` in a file an
agent reads) stays text: only the template's own structure is parsed for
special tokens (#292).

### `omph-server` in full

```
omph-server <model.omph> [options]
```

What it serves, one request at a time and in the OpenAI wire format:
`GET /health`, `GET /v1/models`, `GET /v1/models/<alias>`,
`POST /v1/chat/completions` and `POST /v1/completions` (the three `/v1/*` paths
are also served without the prefix). The body of a chat request is the
template's `messages`; a chat's next turn prefills only its new tokens (the
cache is the engine's,
[#158](https://github.com/Nihmar/omphalos/issues/158),
[#179](https://github.com/Nihmar/omphalos/issues/179)), so a client that keeps
the conversation growing stays fast.

#### Options

| option | default | effect |
|---|---|---|
| `--host H` | `127.0.0.1` | address to bind |
| `--port P` | `8080` | port |
| `--ctx N` | `8192` | KV capacity in tokens: the hard limit of one conversation. A longer prompt is a 400; VRAM grows with it (~26 KiB per token with the default K/Q8 + V/Q4 cache, 0.87 GB at 32k, [#58](https://github.com/Nihmar/omphalos/issues/58)) |
| `--chunk N` | `512` | tokens per prefill chunk, i.e. the size of the activation buffers |
| `--chat-template NAME` | `original` | the chat template the server renders: `original` is the GGUF's own, `sharp` the vendored **Qwen Sharp** template ([#392](https://github.com/Nihmar/omphalos/issues/392)); both are C++ renderings, byte-identical to their Jinja source. Sharp accepts extra `chat_template_kwargs`: `terse` (bool, default true: the terseness block after the system prompt), `reasoning_effort` with its own levels and aliases (`none`/`off`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`/`ultracode`/`extreme`), `preserve_reasoning`, `suppress_tool_instructions`, `auto_disable_thinking_with_tools`, `tool_call_format` (`xml`/`json`), `max_tool_arg_chars`, `max_tool_response_chars`, `add_vision_id`. `/props` reports the active one as `chat_template_name` |
| `--alias NAME` | the file name, minus a `.omph` suffix | the model id in `/v1/models` and in every response |
| `--no-mtp` | off | do not load the MTP block: no speculative drafts, -352 MiB of VRAM |
| `--dflash FILE` | off | draft with a DFlash2 drafter `.omph` (7 drafts per step) instead of the MTP block |
| `--cache-ram MIB` | `2048` | pinned host RAM for **sequence checkpoints** (`0`: none): an answer that is retried, or a history whose reasoning was dropped, resumes from a checkpoint instead of prefilling again |
| `--kv-ram MIB` | `8192` | pinned host RAM for **whole conversations** (`0`: none): a prompt that leaves the cached conversation saves it first, one that continues a saved conversation restores it |
| `--mmproj FILE` | off | the vision encoder: images as base64 `data:` URLs, encoded on the CPU (needs a build with `OMPH_LLAMA_DIR`) |
| `--api-key KEY` | off | require `Authorization: Bearer KEY` on everything but `/health` |
| `--cors ORIGIN` | off | allow browser requests from `ORIGIN` (`*` for any), preflight included |
| `--log-json` | off | one JSON object per line on stderr for the ready line, a request's start and progress and its summary, instead of the human lines ([#304](https://github.com/Nihmar/omphalos/issues/304): `tools/tui/log.py` reads both) |
| `--tools LIST` | off | llama.cpp's server-side agent tools the web UI offers the model: `read_file`, `file_glob_search`, `grep_search`, `exec_shell_command`, `write_file`, `edit_file`, `get_info`, or `all`. They run with this process's permissions — files and shell — so enable them only where that is trusted; on a non-loopback `--host` they are refused unless `--api-key` is set ([#380](https://github.com/Nihmar/omphalos/issues/380), [#387](https://github.com/Nihmar/omphalos/issues/387)) |
| `--agent` | off | `--tools all`, llama.cpp's shortcut |
| `--temp T` | `0` | default temperature; `0` is greedy, the fastest path |
| `--top-k K` | `0` | default top-k; `0` is off |
| `--top-p P` | `1` | default top-p; `1` is off |
| `--min-p P` | `0` | default min-p; `0` is off |
| `--repeat-penalty P` | `1.0` | default `repeat_penalty`; `1` is off |
| `--repeat-last-n N` | `64` | the tokens the three penalties look at; `0` is off |
| `--frequency-penalty P` | `0` | default `frequency_penalty` |
| `--presence-penalty P` | `0` | default `presence_penalty` |
| `--max-tokens N` | `-1` | default cap per request; `-1` runs until the context is full |

A numeric option whose value is not entirely a number is refused, naming the
flag and the value it got (`--top-p 0.95--top-k`, a flag pasted without its
space, used to set `top_p` to 0.95 and ignore the rest; #306) -- a typo cannot
configure a run half-way.

A request's `Host` must be the address the server is bound to, or `localhost` /
a loopback literal: a DNS-rebinding page presents its own name and gets a 403.
A wildcard bind (`--host 0.0.0.0`) accepts any `Host`, since it cannot name
itself. POSTs must say `Content-Type: application/json` (a `text/plain` POST is
a CORS-simple request a web page could send without a preflight), the `--api-key`
comparison is constant-time and the scheme is case-insensitive, and a client
that hangs up stops the request within a token or a prefill chunk -- streamed or
not, instead of decoding to the context's end. Reading a request allows 10 s per
`recv` and 2 minutes in total, so an idle preconnect or a byte-dribbling client
cannot hold the one-connection server ([#338](https://github.com/Nihmar/omphalos/issues/338)).

Every sampling option is only a **default for requests that leave that field
out**: a client that sends its own wins. Greedy and sampled requests both
decode speculatively (MTP drafts, or DFlash2's, plus n-gram drafts when the
context repeats); the one exception is a *penalized greedy* request, whose
argmax has to run on the host and therefore gives up the drafts.

#### Request fields

The OpenAI fields a request may carry, and what the engine does with them.
A field the engine knows but does not implement (`logit_bias`), and any value
out of range or of the wrong type, is refused with a 400 naming it -- never
dropped in silence ([#284](https://github.com/Nihmar/omphalos/issues/284)).

| field | notes |
|---|---|
| `messages` | required for chat: `{role, content, reasoning_content?, tool_calls?}`, `content` a string or a list of parts (`text`, `image_url`). `developer` is read as `system` |
| `model` | ignored: the server serves the one model it was started with |
| `tools` | declarations in the OpenAI shape; the template renders them into the prompt, and `<tool_call>` blocks in the answer come back as `tool_calls` |
| `tool_choice` | only `"none"` (drop the tools from the prompt) |
| `chat_template_kwargs` | `enable_thinking` (bool: the engine's `<think>` block, on unless turned off), `reasoning_effort` (`xhigh`/`medium`/`low`, the template's own switch, default `xhigh`), `preserve_thinking` (bool, default true: keep the history's reasoning blocks in the prompt). With `--chat-template sharp`, also `terse`, `preserve_reasoning`, `suppress_tool_instructions`, `auto_disable_thinking_with_tools`, `tool_call_format`, `max_tool_arg_chars`, `max_tool_response_chars`, `add_vision_id` ([#392](https://github.com/Nihmar/omphalos/issues/392)) |
| `reasoning_effort` | top level: `off`/`none`/`minimal` turn thinking off, `low`/`medium`/`xhigh` set it, `high` reads as `xhigh`; with `--chat-template sharp` its own levels and aliases are accepted too (`off`/`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`/`ultracode`/`extreme`) |
| `temperature` | `0` (or absent, with no default set) is greedy. Range `[0, 2]` |
| `top_p`, `top_k`, `min_p` | applied in that order after the penalties; `top_p 1`, `top_k 0`, `min_p 0` are off |
| `seed` | integer; makes the sampled draw reproducible |
| `repeat_penalty` | llama.cpp's, `1.0` is off. `repetition_penalty` is accepted as the vLLM spelling |
| `repeat_last_n` | the window the three penalties look at; `0` is off |
| `frequency_penalty`, `presence_penalty` | OpenAI's, `[-2, 2]`, in the same window |
| `max_tokens`, `max_completion_tokens` | positive integer; absent means the server's `--max-tokens` |
| `stop` | a string or a list of strings; the text from the first hit on is dropped |
| `stream` | SSE `chat.completion.chunk` / `text_completion` events |
| `stream_options.include_usage` | adds a final chunk with the `usage` object |
| `n` | must be `1` (the engine serves one sequence) |
| `response_format` | chat only: `{"type": "text"}` (free text), `{"type": "json_object"}` (any JSON object) or `{"type": "json_schema", "json_schema": {"name", "strict", "schema"}}`. See [Constrained JSON](#constrained-json) below |
| `logit_bias` | refused: not implemented. Send `{}` or nothing |
| `image_url` parts | `data:` URLs only (`data:image/png;base64,...`), one per image item; `--mmproj` is required and its `<|image_pad|>` placeholder must line up with the images. Audio, video and file parts are refused |
| `prompt` | `/v1/completions`: a string, token ids, or a batch of one -- no chat template, so no reasoning split |
| `add_generation_prompt` | ignored for chat: the server always appends the assistant's turn (that is what a chat request means here) |
| `echo` | `/v1/completions`: prepend the prompt to `choices[0].text` |

#### Constrained JSON

With `response_format` the answer is decoded under a grammar: every token must
continue a JSON text that conforms to the schema (`strict` or not), and the
generation stops, with `finish_reason` `stop`, when the JSON is complete.
Drafts keep working: one that breaks the grammar is rejected. With thinking on,
the reasoning is free and the constraint starts after `</think>`; with
`enable_thinking: false` it starts at the first token.

The schema subset: `object` (`properties`, `required`,
`additionalProperties: false`), `array` (`items`, `maxItems`), `string`,
`integer`, `number`, `boolean`, `null`, an `enum` of strings with or without
`type`, and `{}` for any value, nested freely. `title`, `description`,
`default`, `examples`, `$schema` and `$comment` are accepted and constrain
nothing. Any other keyword (`minItems`, `pattern`, `anyOf`, `$ref`, a list of
types, ...) is a 400 that names it.

What to know when using it:

- Keys come out in the order of `properties`, each at most once; keys not in
  `required` may be left out, and unlisted keys are never written.
- The schema is **not** added to the prompt: describe the wanted answer there
  too, the grammar only forbids what does not fit.
- `max_tokens`, a `stop` string or a full context can still cut the answer
  short, and then it is not whole JSON (`finish_reason` is `length` for the
  first and the last).
- The grammar cannot repair what the model meant: told nothing about JSON, a
  model may close a string at a quotation mark it forgot to escape, or write
  `547,000` where the grammar reads `547` and a comma. Asking for JSON in the
  prompt avoids most of it.
- To keep a model from looping, whitespace is limited to what a serializer
  writes, integers and fractions to 18 digits, exponents to 2.
- It cannot be combined with `tools` (400), unless `tool_choice` is `"none"`.

On the 27B a constrained answer takes the same time as the free one when greedy
and 1.2-1.4 % more at temperature 0.3, with MTP and with DFlash2
(`bench/results/json-constraint.txt`).

#### Web UI

With the build's `-DOMPH_WEBUI_DIR=<llama.cpp>/build-hip/tools/ui/ui-gzip/_gzip` (or a
plain `tools/ui/dist`), opening `http://127.0.0.1:8080/` serves **the same web UI
`llama-server` serves**: the identical files, one exact route per asset, the
content's SHA-256 as the ETag (304 on `If-None-Match`), `Content-Encoding: gzip`
when the tree is the gzip stage (a client that does not accept gzip gets 415,
as in llama.cpp), `Cache-Control: immutable` for the hashed assets and
`no-cache` for the index, service worker, manifest and version file, and
COEP/COOP on the index. The UI talks to the OpenAI endpoints plus
`GET /props` (defaults, context, the GGUF's chat template, modalities) and
`GET /slots`; `endpoint_slots` is on while `endpoint_props` and
`endpoint_metrics` are off, and llama.cpp's other routes (`/metrics`, `/tools`,
`/models/load|unload|sse`, `/v1/stream` + lookup, the completion control
endpoint) answer a 501 in the OpenAI error shape instead of a 404. A build
without the assets answers 404 at `/` and is otherwise unchanged.

The assets are never copied into the repository: the CMake script
(`engine/cmake/embed_webui.cmake`) embeds the tree at build time, so the UI
stays whatever llama.cpp version the path points at; the commit of that tree
is recorded at build time and `/props` reports it as `webui_llama_commit`
([#393](https://github.com/Nihmar/omphalos/issues/393); the reference itself
is pinned in `bench/llama.cpp.pin`, `docs/llama-refresh.md` is the refresh
checklist).

#### Tools

With `--tools` (or `--agent`) `omph-server` serves the same tool API llama.cpp's web UI reads, so the UI's tool page works: `GET /tools` lists the enabled ones with their OpenAI function declarations, `POST /tools` runs one (`{tool, params}`, `{"error": ...}` on failure, `{"plain_text_response": ...}` or structured JSON on success, the `x-tool-cwd` header overriding the working directory). The seven tools are llama.cpp's, with its names, parameter schemas, output caps (16 KB reads and shell output, 100 hits, a 10 s default / 60 s max shell timeout) and path rules (relative to the server's working directory; listings respect `.gitignore` through `git ls-files` when the directory is a repository, with a junk-directory walk otherwise).

They are **off by default and dangerous when on**: they read, write and execute with this process's permissions on this machine. There is no sandbox yet (llama.cpp's `--tools-runtime` container/ssh isolation is a follow-up), and the API key, when set, protects `/tools` like `/props`. `POST /tools` requires `Content-Type: application/json` like the completion routes, so a `text/plain` POST from a web page (a CORS-simple request, no preflight) gets the same 415 ([#387](https://github.com/Nihmar/omphalos/issues/387)). On a non-loopback `--host` the server refuses to start with `--tools` unless `--api-key` is set. Without the flag the route answers 403, so a client can tell "no tools" from "no server".

The tools are also bounded so one call cannot take the server down ([#389](https://github.com/Nihmar/omphalos/issues/389)): file reads stream line by line (`read_file` at most 16 KB; `grep_search` 16 MiB per file, 1 MiB per line, 100 hits and a 15 s budget for the whole search, with a note when a file was cut); `edit_file` refuses files over 16 MiB; `write_file` and `edit_file` write through a temporary file renamed in place, so a failed write cannot destroy the file it replaces; process output and file contents are sanitized to valid UTF-8 (binary bytes become `U+FFFD`) so the JSON stays valid; `grep_search` refuses patterns that nest quantifiers (`(a+)+$` and friends), which `std::regex` backtracks on exponentially with no deadline, and catches the engine's own match-time `regex_error`. `exec_shell_command` no longer waits for a command's background children (`sleep 60 & echo hi` returns as soon as the shell exits) and every descriptor it opens is close-on-exec, so a daemon a tool starts does not inherit — or hold open — the server's port.

#### Responses

A chat answer splits at `</think>`: everything before it is
`choices[0].message.reasoning_content`, everything after it is `.content`, and
`<tool_call>` blocks in the content become `.tool_calls` (arguments as a JSON
string, OpenAI's shape). `finish_reason` is `stop` (an end-of-generation token
or a stop string), `length` (the cap, or the context filling up) or
`tool_calls`. Streamed and whole answers carry the same text; the streams hold
back text that may still become a tag or a stop string, so a delta boundary is
not a token boundary.

The full response also carries llama.cpp's `timings` object (`cache_n`,
`prompt_n`, `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`,
`predicted_n`, `predicted_ms`, `predicted_per_token_ms`,
`predicted_per_second`, `draft_n`, `draft_n_accepted`); a streamed request can
ask for it on **every** chunk (`timings_per_token: true`, what llama.cpp's web
UI sends) and for the prefill's `prompt_progress`
(`{total, cache, processed, time_ms}`, `return_progress: true`), which is what
makes the UI's live speeds and progress bar move; `sse_ping_interval: N` adds
a `:` keep-alive comment when the stream has been silent that long (#382). It
also carries an OpenAI `usage` with `prompt_tokens_details.cached_tokens`: how
much of the prompt the cache already held, which is what a client can use to
tell a resumed conversation from a fresh prefill.

Errors are OpenAI-shaped (`{"error": {"message", "type", "param",
"code"}}`): 400 for a malformed request, a prompt longer than `--ctx`, or
image placeholders that do not match the images, 401 without the API key, 405
for a wrong method.

#### Log

On stderr, per request: the ready line (the model, the context), a progress
line every 3 seconds while **prefilling** (`  prefill 12288 / 98255 tokens, 820
t/s`) and while **decoding** (`  2048 tokens, 39.1 t/s (last 3 s: 40.7 t/s),
drafts accepted 71 %`), then the summary: the sampling the request ran with,
the prompt tokens and how many of them the cache held or restored, the prefill
and decode times and rates, the drafts accepted and the stop reason
(`(client gone)` when the client left first). Nothing for a minute means the
model is loading or the prompt is prefilling, not that the server is hung --
with `--cache-ram`/`--kv-ram` a continued conversation resumes instead of
prefilling and says so (`restored`).

With `--log-json` those events are one JSON object per line on stderr instead
(`{"event": "ready", ...}`, `request_start`, `progress`, `request`), the shape
`tools/tui/log.py` reads; the `progress` events carry `phase` (`prefill` with
`total`, `decode` with `last_t_s` and the drafts), and the summary carries every
timing the human line printed. Anything that is not one of those events (a
startup error, the ablation banner, the images' line) stays human.

#### Environment

The server passes `OMPH_*` through to the engine. The ones worth knowing when
serving (the complete list, with the diagnostics and the ablations, is in
[AGENTS.md](AGENTS.md)):

| variable | effect |
|---|---|
| `OMPH_KV_K4_LAYERS=i,j,...\|none` | K in Q4 on those attention layers (0-15), Q8 on the rest; the default is the eight measured least sensitive ([#175](https://github.com/Nihmar/omphalos/issues/175)), `none` is K8 everywhere |
| `OMPH_KV_K4` | K4 on every layer: the most aggressive cache, measured over llama.cpp's q8_0/q4_0 KL budget (#175): an experiment |
| `OMPH_KV_F32`, `OMPH_KV_HOST` | exact f32 KV in VRAM / in pinned host RAM (references, much more memory) |
| `OMPH_KV_WINDOW` | every query reads its last N keys exactly from an FP16 ring (default 512, `0` off) |
| `OMPH_MTP_WINDOW` | the MTP block's KV window (default 16384: 16 sinks plus the last 16k-32k positions), -150 MiB of VRAM at 128k |
| `OMPH_DRAFT_VOCAB` | drafts over the first N token ids (default 98304), a few percent faster |
| `OMPH_NGRAM`, `OMPH_NGRAM_MIN` | n-gram (prompt lookup) drafts instead of the model's (default on; `OMPH_NGRAM=0` off) |
| `OMPH_DFLASH_KEEP`, `OMPH_DFLASH_PMIN` | how many of DFlash2's 7 drafts to keep |
| `OMPH_GEMM_MIN` | the token count from which `--gemv` runs take the prefill GEMM path (default 16) |
| `OMPH_OVERLAP` | a side stream for sibling GEMVs (off by default: the persistent-warp GEMVs fill the GPU alone) |
| `OMPH_HOST_ARGMAX` | greedy argmax on the host instead of the device |
| `OMPH_TIMING` | VRAM after load and a per-step timing line on stderr |

### `omph-tui`: the server in a terminal

`omph-server` has a terminal UI that composes the command, runs it and shows
what it did: the server's options in a form, its log as it writes it, and one
row per request. It wraps **one** server process, and it is the way to work
over ssh -- a phone in portrait reflows (the form stacks above the log and the
table keeps the columns that answer "cache hit? how fast? did it stop?").

```sh
cd tools
uv run python omph_tui.py                          # the repo's model + DFlash2 drafter + mmproj, coding-agent
uv run python omph_tui.py --model $M --dflash ""   # another model, on the MTP head
uv run python omph_tui.py --profile long-context
```

- **The model, the DFlash2 drafter and the vision encoder** default to the
  repository's own `models/` files of the model's family (Ornith has no drafter
  and no encoder), so the form starts on the same "everything on" setup as the
  recipes above. To change model, pick it in the `switch model` list at the top
  of the `Model` tab (every `.omph` in `models/`), press `m` / `F6` to toggle
  between the two, or start with `--model ornith` / `--model qwen3.8`: its
  drafter and encoder come with it and the rest of the form stays (#527, #532); `--dflash ""` clears the drafter and starts
  on the MTP head, `--mmproj ""` starts without vision (the encoder runs on the
  CPU: no VRAM), and the fields can be edited or emptied in the `Drafting` and
  `Vision` tabs.

- **The form** is one tab per group of the tables above (`Model`, `Sampling`,
  `Drafting`, `Cache`, `Vision`, `Advanced`): the same options and defaults as
  the flags, the `OMPH_*` switches included. `1`..`6` jump to a tab.
- **`s` / `F2` starts** the server with the form's values; `x` / `F3` stops it
  (its process group too: the TUI never leaves an orphan holding VRAM), `r` /
  `F5` restarts. `F9` / `c` shows the exact `argv`, the environment line and
  the pre-flight checks (model, port, other servers, VRAM estimate) before
  anything runs; `F10` / `y` copies that command.
- **The log** is the server's own stderr, so it also shows the requests another
  client (pi, curl) sent; `e` filters it to errors, `ctrl+l` clears it. A
  prompt in flight shows its prefill percentage, then its decode rate.
- **The table** has one row per request: prompt and cached tokens, prefill and
  decode rates, drafts accepted, stop reason. `enter` (or a double click on a
  row) opens the detail, where `c` copies the request as JSON; `F8` writes the
  whole table to a CSV.
- **`p` / `F7`** loads, saves (`s`) or deletes (`d`) a profile: the
  `coding-agent` recipe below, `long-context`, `fast`, `vision`, `default`, the
  MoE model's `moe-chat` and `moe-coding-agent` (K4/V4, a 1024 chunk for long
  prompts), or your own under `~/.config/omphalos/profiles.json`. A profile's
  empty file fields mean its model family's files. `--profile` picks the one
  the form starts from.
- **`t`** sends a small test prompt through the running server, the quick way
  to prove a configuration end to end before pointing an agent at it.

Keyboard and mouse are both first class; every action has a letter because a
phone's soft keyboard has no F-keys. `--exec CMD` runs any command instead of
the server and `--demo FILE` replays a saved log, which is how the UI is
developed and tested without a GPU. The full option, key and mouse tables are
in [docs/tools.md](docs/tools.md#omph-tui).

The same UI is also one file, no install and no `uv`: `tools/appimage/build.sh`
writes `omph-tui-x86_64.AppImage` (~81 MiB; a relocatable CPython, Textual and the
engine inside -- `omph-server` with the libraries it needs beyond the system's and
ROCm's -- while ROCm itself and the weights stay on the host, and `AppRun` finds
your `models/`). If FUSE is missing, `APPIMAGE_EXTRACT_AND_RUN=1` runs the same
file (#534).

### Serving a coding agent

An agent whose model entry has no sampling parameters does not send
`temperature`, so the server's default applies: greedy. On a reasoning model
at a 20k-100k context that is the fastest way to a repetition loop -- a whole
session with pi (`provider: omphalos`, 2026-10-04) ended in five
`pi-loop-police` truncations
([#285](https://github.com/Nihmar/omphalos/issues/285)). Serve an agent with
the sampler Qwen recommends for thinking mode, and with a cap on a runaway
turn:

```sh
cd /path/to/omphalos
M=models/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.omph   # or wherever your .omph is
engine/build/omph-server $M --ctx 131072 \
    --temp 0.6 --top-p 0.95 --top-k 20 \
    --repeat-penalty 1.1 --repeat-last-n 1024 \
    --max-tokens 16384 \
    --dflash models/Qwen3.8-27B-DFlash2-Q4_K_M.omph
```

`M=` is repeated here because this block is copied on its own: with an empty
`$M` the first argument becomes the model path and the engine answers
`unknown option 131072`.

- `--max-tokens` (default: until the context is full) bounds one turn: without
  it a runaway generation can decode the whole 131k.
- **repetition**: `--repeat-penalty 1.1 --repeat-last-n 1024` (llama.cpp's
  sampler, #298) is the cheap first thing to try: a window that long covers a
  repeated paragraph, while the default 64 only covers repeated phrases. It
  scales the logits of the window's tokens (sign-aware), so it also touches
  the identifiers a coding session legitimately reuses: lower it to 1.05 if
  the answers get worse, not the repetition away.
- thinking is on by default, and `preserve_thinking` (the template's default,
  as in llama.cpp) keeps every earlier reasoning block in the prompt. A client
  turns thinking off with `"chat_template_kwargs": {"enable_thinking": false}`
  (or `"reasoning_effort": "none"`), and drops the history's reasoning with
  `{"preserve_thinking": false}`.
- `--temp`/`--top-p`/... only set what a request leaves out; a client that
  sends its own sampling wins. A sampling field the engine does not implement
  is refused, not ignored (#284).
- the same options have a terminal UI: `uv run python omph_tui.py` in `tools/`
  ([the section above](#omph-tui-the-server-in-a-terminal)); it starts the server from a
  form, shows its log and one row per request, and works over ssh from a phone.

pi (`~/.pi/agent/models.json`) does not know a custom provider is a reasoning
model, so it sends no temperature and its thinking level does nothing.
Declaring both makes it send them (`off` -> `enable_thinking: false`, so the
engine's sampler is the only variable left):

```json
{
  "providers": {
    "omphalos": {
      "baseUrl": "http://localhost:7070/v1",
      "api": "openai-completions",
      "apiKey": "unused",
      "piGuiCustomEndpoint": true,
      "models": [{
        "id": "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.omph",
        "name": "Qwen3.8-27B (omphalos)",
        "reasoning": true,
        "thinkingLevelMap": { "off": "off", "low": "low", "medium": "medium", "high": "xhigh" },
        "contextWindow": 131072,
        "maxTokens": 16384,
        "samplingParams": { "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                            "repeat_penalty": 1.1, "repeat_last_n": 1024 },
        "compat": { "thinkingFormat": "qwen-chat-template", "supportsReasoningEffort": false,
                    "supportsDeveloperRole": false, "supportsStore": false,
                    "maxTokensField": "max_tokens" }
      }]
    }
  }
}
```

`engine/examples/capi_demo.c` shows the C ABI: load, tokenize, tokenize a chat
request (`omph_chat_tokenize`), generate with a token callback.
