# AGENTS.md

Working instructions for AI coding agents in **omphalos**. These rules are mandatory.
[PLAN.md](./PLAN.md) is the source of truth for the design and its rationale; this file is the source of truth for *how work is done* in this repository.

## What this project is

**omphalos** is a from-scratch, highly optimized inference engine for a single model on a single GPU: `Qwen3.8-27B` (GSQ-RCO GGUF) on an AMD Radeon RX 9060 XT 16 GB (RDNA4, `gfx1200`, ROCm, Linux/CachyOS).

Priorities, in order: **1) VRAM savings — 2) decode speed — 3) prefill speed**. Vision runs on CPU and its latency is irrelevant. The engine is deliberately not generic: do not add generality it does not need.

### Non-negotiable constraints

- Weights stay **bit-exact** with the source GGUF: lossless reorder/re-layout only. **Never re-quantize.**
- Vision (`mmproj`) runs on **CPU**, never in VRAM.
- Python runs **only through `uv`** (`uv run` / `uvx`). Never `sudo pip`, never `--break-system-packages`, never the system Python.
- MTP must **not** slow down prefill.
- ROCm / HIP (`gfx1200`) is the reference backend.

## Language policy

- **Everything in the repository is written in English**: code, identifiers, comments, commit messages, branch names, issue and PR titles/bodies, documentation, file names.
- Conversation with the maintainer may be in Italian. The conversational language never leaks into artifacts: if a discussion happens in Italian, every commit, issue and document that comes out of it is still written in English.

## Git workflow

- **One branch per feature/fix; never commit directly to `main`.**
  - Naming: `<type>/<issue-number>-<short-slug>` — e.g. `feat/12-wmma-prefill-gemm`, `fix/31-deltanet-snapshot-offset`. If no issue exists yet, create one first (see below).
  - Types: `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore`.
- **Commit frequently.** Many small, focused commits, each leaving the tree buildable; never batch unrelated changes into one commit.
- **Conventional Commits** in the imperative mood, in English: `feat: ...`, `fix: ...`, `docs: ...`, `perf: ...`.
- Reference the issue in commits: `Refs #<n>` while in progress, `Closes #<n>` when the work completes. Merge back to `main` through a PR (`gh pr create`) that closes the issue.
- Every AI-authored commit ends with the authoring agent's co-author trailer — for Command Code:

  ```
  Co-authored-by: CommandCodeBot <noreply@commandcode.ai>
  ```

  Pass the message via HEREDOC: `git commit -F - <<'EOF' ... EOF`.
- **Never commit large artifacts** (model files, converted weights, profiler dumps). `models/` is local-only and git-ignored. Benchmark results are the exception: CSV files under `bench/`, tagged with the engine commit hash (PLAN.md §17).

## GitHub issues — work tracking and decision log

`gh` is installed and authenticated (account **Nihmar**; repo `Nihmar/omphalos`). Use it directly — no additional setup is needed.

- **Track all work in issues.** Before starting anything non-trivial, create or find its issue: `gh issue create --title "..." --body "..."`. One issue per feature, fix, or milestone-sized unit; mention the relevant PLAN.md milestone ( §18) in the body.
- **Document decisions in the issue, not only in code.** When a design or implementation decision is made, add a comment with: context, alternatives considered, chosen option, rationale (`gh issue comment <n>`). The issue thread is the project's decision log; code comments and PR descriptions point back to it.
- When a decision changes the design, **update PLAN.md in the same change** and say so in the issue.
- When a `[verify]` item from PLAN.md ( §19) is resolved, record the finding in the relevant issue and update PLAN.md.

## Toolchain

- Engine: **C++20 + HIP**, CMake ≥ 3.21 (`CMAKE_HIP_ARCHITECTURES=gfx1200`).
- Tooling, reference implementation, validation: **Python via `uv`** + NumPy.
- Profiling and reference builds: `rocprofv3`, `hipblaslt-bench`, `rocminfo` / `amd-smi`, llama.cpp (HIP/Vulkan/CPU), `gguf-dump` (PLAN.md §6–§7).
  The llama.cpp reference is pinned in `bench/llama.cpp.pin` (upstream tag + the RX 9060 XT overlay; #393): every comparison runs at it, every result records it (`llama_commit`), and `tools/llama_pin.py --check <checkout>` says whether a checkout is the pin (`OMPH_LLAMA_STRICT=1` refuses another one). The refresh procedure is `docs/llama-refresh.md`, reminded by `.github/workflows/llama-pin.yml`.
- Once build/test/bench entry points exist, their exact commands are documented here.

## Entry points

Model paths used below: `models/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (local, git-ignored) and the `.omph` file `omph-convert` writes from it (#178). The options of every binary are documented in [docs/tools.md](./docs/tools.md); this file lists the commands. The engine binaries that run the model (`omph-run`, `omph-generate`, `omph-server`, `omph-capi-demo`, the C ABI) load only `<model.omph>`; the validation tools and scripts take the GGUF (they derive the `.omph` next to it, `tools/omph_model.py`).

```sh
# build
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j

# the llama.cpp reference (#393): which checkout a build/measurement came from
# (bench/llama.cpp.pin; OMPH_LLAMA_STRICT=1 refuses another checkout)
uv run python tools/llama_pin.py --check <llama.cpp>/build-hip/bin

# build with the web UI (#378): llama.cpp's UI assets embedded at build time, so
# omph-server serves the same page llama-server does at / (the asset tree's checkout
# HEAD is what /props reports as webui_llama_commit; #395: the walk-up finds it even
# when OMPH_WEBUI_DIR is a build directory inside the tree - the pin v0.6.0 is
# d8123504). Without OMPH_WEBUI_DIR the server answers /sw.js with llama.cpp's
# self-destroying worker, so a browser that used another UI drops it (#395).
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release \
    -DOMPH_WEBUI_DIR=<llama.cpp>/build-hip/tools/ui/ui-gzip/_gzip   # or tools/ui/dist

# build with vision (#160): llama.cpp's mtmd from a CPU-only llama.cpp build (out of tree;
# every GPU backend off: the encoder must never touch VRAM), then point the engine at it
cmake -S <llama.cpp> -B /var/tmp/omphalos-llama-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
cmake --build /var/tmp/omphalos-llama-cpu -j --target mtmd llama
cmake -S engine -B engine/build -DOMPH_LLAMA_DIR=<llama.cpp> -DOMPH_LLAMA_LIB=/var/tmp/omphalos-llama-cpu/bin

# convert the GGUF once (#178): weights repacked into the kernels' layouts and verified bit for bit,
# the metadata (tokenizer, chat template) copied, the source SHA-256 recorded; ~1 min, 11.3 GiB.
# The engine refuses an .omph of another format version (IQ3_S tiles: 2; IQ3_XXS tiles: 3;
# IQ4_XS and Q4_K tiles: 4, #244; IQ2_S, Q2_K, IQ2_XS, IQ2_XXS tiles: 5, #253;
# Q6_K tiles: 6, #258; IQ1_M tiles: 7, #275; Q8_0 and Q5_K tiles: 8, #563):
# reconvert (the DFlash2 drafter .omph too)
engine/build/omph-convert <model.gguf> [<model.omph>]

# the MoE model's expert cache (#512): when its experts do not fit VRAM, each layer keeps a
# fixed set + 32 LRU slots in VRAM (pooled across the layers of one expert layout, #550) and
# pinned copies of the rest (~7.2 GiB of RAM). The fixed
# set is the measured hot one when <model.omph>.experts exists: add a run's picks to it with
engine/build/omph-run <model.omph> <tokens.txt> /tmp/x.f32 --last-logits --gemv --generate 400 \
    --gen-out /tmp/g.txt --moe-counts <model.omph>.experts   # a few varied prompts; then reload
# the MoE model's checks (#497): its chat template is the Qwen3.5 one ("original" follows the
# file; sharp is refused), per-layer outputs against a golden dump of the same file
# (tools/native/dump_tensors on the pin's CPU build), the tokenizer and the template vs llama.cpp
cd tools
uv run python check_gpu_run.py ../models/Ornith-1.5-35B-A3B-Q4_K_M.gguf --dump <dump-dir> --layers
uv run python check_chat_template.py ../models/Ornith-1.5-35B-A3B-Q4_K_M.gguf <llama.cpp>/bin/llama-tokenize
uv run python check_tokenizer.py ../models/Ornith-1.5-35B-A3B-Q4_K_M.gguf <llama.cpp>/bin/llama-tokenize --fuzz 200
uv run python check_server.py --model ../models/Ornith-1.5-35B-A3B-Q4_K_M.gguf
# the router's expert picks vs an exact one, on llama.cpp's own router inputs (#544): a dump of
# only those tensors (native/dump_tensors ... --only attn_post_norm,ffn_moe_logits), then
uv run python moe_router_precision.py ../models/Ornith-1.5-35B-A3B-Q4_K_M.gguf <dump-dir>
cd ..

# tokenizer (#148): text on stdin -> ids, or --decode ids -> text (reads a .gguf or an .omph)
engine/build/omph-tokenize <model.gguf> [--no-parse-special] [--chat-template original|sharp] < prompt.txt > tokens.txt
# chat template (#150): a JSON request {messages, tools?, add_generation_prompt?,
# enable_thinking?, ...} on stdin -> the prompt (--chat) or its ids (--chat-ids)
engine/build/omph-tokenize <model.gguf> --chat-ids < request.json > tokens.txt

# generation (#152): text, a chat request (--chat) or ids (--prompt-ids) in, streamed text out;
# greedy uses MTP speculation, --temp/--top-k/--top-p/--min-p/--seed sample, --then FILE a next turn,
# --repeat N the same request again (resumes from a checkpoint), --cache-mib N (0: no checkpoints),
# --mmproj FILE --image FILE (one per image item, i.e. one per image-pad token), --force IDS
# --chat-template original|sharp (the GGUF's template or the vendored Qwen Sharp, #392)
# --logits-out FILE
# (teacher-forced logits, validation)
engine/build/omph-generate <model.omph> --chat --max 256 < request.json

# the C ABI (include/omphalos.h, #154) from plain C: load, chat, tokenize, generate; with an mmproj
# and an image, one more turn about it (images in omph_generate_params, #180)
engine/build/omph-capi-demo <model.omph> [<mmproj.gguf> <image>]

# OpenAI-compatible server (#156): /v1/chat/completions, /v1/completions, /v1/models, /health;
# streamed or not, reasoning_content / tool_calls; one request at a time on 127.0.0.1:8080.
# Logs to stderr a progress line every 3 s of decoding (tokens, t/s, drafts accepted) and a summary
# per request (#231); --log-json makes those events one JSON object per line (#304). Serves llama.cpp's
# web UI at / when built with OMPH_WEBUI_DIR (#378): /props, /slots and the assets; --tools LIST|all
# (—agent) enables llama.cpp's server-side agent tools the UI lists (#380); --dflash FILE:
# draft with the DFlash2 drafter (#245) instead of the MTP block
# (convert z-lab/Qwen3.8-27B-DFlash2-GGUF's Q4_K_M with omph-convert; also for omph-generate, omph-run).
# Options: --host --port --ctx --cache-ram MIB (sequence checkpoints in host RAM, #158; default
# 2048) --kv-ram MIB (whole conversations in host RAM: a prompt that leaves the cached one saves
# it, one that continues a saved one restores it, #179; default 8192) --mmproj FILE (images as base64 data: URLs, #160) --alias --api-key --cors ORIGIN, request defaults --temp
# --top-k --top-p --min-p --max-tokens (default greedy: speculative MTP decoding), and
# --cache-dir DIR --cache-dir-mib N: the saved conversations mirrored to disk (#437,
#     default off / 8192 MiB): a restart resumes a 9.4k context in 754 ms against a
#     9365 ms prefill, 29.7k in 1558 ms against 32348 ms (bench/results/disk-cache-437.txt);
#     the files are keyed by the .omph's source digest and verified (FNV) before use
# --chat-template original|sharp (#392: the GGUF's own template or the vendored Qwen Sharp,
# whose `terse` / effort aliases / tool_call_format / max_tool_*_chars kwargs go through
# chat_template_kwargs; /props reports it as chat_template_name), and
# llama.cpp's penalties sampler (#298) --repeat-penalty P --repeat-last-n N --frequency-penalty P
# --presence-penalty P (defaults 1.0 / 64 / 0 / 0, off; a penalized greedy step gives up the
# speculative drafts, the device argmax cannot see them)
engine/build/omph-server <model.omph> [--port 8080]

# the terminal UI around it (#304, #385): the form, the server's log and one row per request,
# no GPU work of its own (it starts the server itself); the models directory is the repo's
# models/, or OMPH_MODELS_DIR (#534, the AppImage's case)
cd tools && uv run python omph_tui.py --profile coding-agent && cd ..

# the same UI as a single file (#534): a relocatable CPython + Textual and the engine inside
# (omph-server and the libraries ldd finds outside the system and ROCm), the models left on the
# host (AppRun looks for OMPH_MODELS_DIR / $PWD/models / $XDG_DATA_HOME/omphalos/models), ~81 MiB,
# no uv needed; the build renders the real widgets headless (--screenshot) and starts the bundled
# engine once, and the AppRun alone is covered by tools/tests/test_appimage_apprun.py
tools/appimage/build.sh
tools/appimage/dist/omph-tui-x86_64.AppImage --model models/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.omph

# full forward pass: prefill + greedy decode (options in the table below)
engine/build/omph-run <model.omph> models/golden/cpu/tokens.txt <out-logits.f32> \
    --gemv --generate 3 --gen-out /tmp/gen.txt [--trace-dir DIR] [--tokens N]

# the decode / verification attention alone on a synthetic cache (#169): kernel time and bandwidth
# of the WMMA and scalar kernels per length and token count, plus the row identity check; seconds.
# --k4: the K4/V4 cache (OMPH_KV_K4)
engine/build/omph-attn-bench [--seq 4096,32768,100000] [--tokens 1,4] [--ctx N] [--chunk K] [--k4]

# decode speed (PLAN.md §17): "step gpu" / "step wall" per token
OMPH_TIMING=1 engine/build/omph-run <model> <tokens.txt> /tmp/x.f32 --last-logits \
    --gemv --generate 65 --gen-out /tmp/gen.txt

# per-block checks against the golden dump (models/golden/cpu, local)
cd tools
../engine/build/omph-dequant <model> <tensor> /tmp/dq.raw
uv run python validate_gpu_dequant.py <model> <tensor> /tmp/dq.raw  # dequant kernel, bit-exact
uv run python check_gpu_linear.py <model> <tensor>  # matmul path
uv run python check_gpu_attn.py <model> <layer>   # attention layers 3 / 7 / 63 (attn_prep +
    # attention_gqa); [--kv q8q4|q4q4 --window 0] the quantized cache, [--chunk 1] the decode path,
    # [--verify] 2..16 tokens in one call against it (bit-identical to 8, #161), [--identity-tokens
    # 2048] the same at a length where the fixed key chunks and the ring wrap matter (#318)
uv run python check_gpu_gdn.py  <model> <layer>   # delta-net layers 0 / 1 / 20 (gdn_step);
    # [--chunk 1|3] the decode path / the conv state carried across calls
uv run python check_gpu_run.py  <model> --layers  # 64-layer stack vs the dump
uv run python check_gpu_mtp.py                    # MTP draft head vs NumPy fed llama.cpp's h
uv run python check_gpu_decode.py [--gemv]        # greedy decode vs the NumPy reference
                                                  # (cached in models/golden/cpu; --refresh)
uv run python check_tokenizer.py <model> <llama.cpp>/bin/llama-tokenize [--fuzz N]
                                                  # tokenizer vs llama.cpp, token for token
uv run python check_chat_template.py <model>      # chat template vs jinja2, byte for byte; with a
    # second argument (llama-tokenize) the chat ids of the same renderings too (#344);
    # --template sharp runs the vendored Qwen Sharp template instead (#392)
uv run python freq_prefix_probe.py --states <trace>/l_out-63.f32 --freq <gen-out> \
    --sizes 32768,98304  # #453: the draft prefix's recall/OOV for an id-ordered vs a
    # frequency-ordered head (offline: gguf-py + the layer-63 hidden states)
uv run python check_chat_template_ab.py [--dflash FILE] --temp 0.6  # #392: the two templates A/B
    # end to end (markers answered, drafts accepted, ms/token); CSV with --out
uv run python check_conversations.py [--spec mtp,dflash] [--image FILE]  # #179: back to a saved
                                                  # conversation: restored, not prefilled, same answer;
                                                  # #339 with --image: the text prefill while the CPU
                                                  # encodes must not shadow the saved conversation
uv run python check_spec_identity.py --model <model.omph> [--dflash FILE]  # #578: speculative greedy
    # against plain greedy on one server, 7 prompts up to 12k tokens: same text
uv run python check_warm_server.py [--mmproj FILE]  # #200: nothing leaks between requests: a warm
    # server's answers (10 prompts, fresh-vs-warm, 2 shuffled orders, 4 configurations) and a
    # canary sentence; needs one server start per prompt for the fresh references (~20 min);
                                                  # #286: a rewritten history (a compaction)
                                                  # resumed from the first checkpoint, against a
                                                  # cold prefill, plus a no-checkpoint control
uv run python check_server.py [--url URL]         # omph-server end to end with the openai
                                                  # client (starts ../engine/build/omph-server)
    [--image <llama.cpp>/tools/mtmd/test-1.jpeg]  # ... and images (the server gets --mmproj)
    [--dflash FILE] [--only-json]                 # with the DFlash2 drafter; response_format alone
uv run python bench_json_constraint.py --url URL  # decode speed with response_format vs without
uv run python check_vision.py --image <llama.cpp>/tools/mtmd/test-1.jpeg
                                                  # images vs llama.cpp, teacher-forced logits
                                                  # (needs tools/native/dump_mtmd_logits)
uv run python compare_logits.py ref.f32 test.f32  # KL + top-1 agreement over every
                                                  # position (e.g. OMPH_KV_F32=1 vs default;
                                                  # OMPH_GDN_EXACT=1 vs default for the WY prefill,
                                                  # #240, which check_gpu_gdn's 10 tokens never reach)
uv run python loop_rate.py [--configs greedy,sampled,k8,k4-all] [--max-tokens N] [--dump DIR]
                                                  # #287: repeat rate of a serving configuration:
                                                  # fixed long-reasoning prompts, or --pi-session FILE
                                                  # --cuts TS to replay a coding agent's own context
                                                  # (tools/pi_session.py rebuilds the request pi sent),
                                                  # through omph-server, scored with loop-police's
                                                  # paragraph-fingerprint rule; CSV in bench/results.
                                                  # --sweep DIR: no run, re-score the --dump files with
                                                  # a grid of loop-police settings (where each would
                                                  # truncate) and the 0.85 paragraph pairs it misses

# long-context KV validation (exact f32 KV kept in host RAM as the reference)
OMPH_KV_HOST=1 engine/build/omph-run <model> <tokens.txt> ref.f32 --logits-tail 512
engine/build/omph-run <model> <tokens.txt> q8.f32 --logits-tail 512   # default: Q8/Q4 KV
bench/m5_llama_kv_kl.sh <llama.cpp-bin-dir> <ctx>   # llama.cpp's own KV-quant KL (budget)
# the same for decode steps: the f32-KV run's greedy tokens forced into the others (#138)
OMPH_KV_F32=1 engine/build/omph-run <model> <tokens.txt> /tmp/p.f32 --last-logits --gemv \
    --generate 64 --gen-out ref.txt --gen-logits ref.f32
engine/build/omph-run <model> <tokens.txt> /tmp/p.f32 --last-logits --gemv --generate 64 \
    --gen-out q.txt --gen-logits q.f32 --gen-force ref.txt   # then compare_logits.py ref.f32 q.f32

# the largest context that actually runs on the 16 GB card (#237): VRAM/GTT after load and
# peak over one long prompt + a decode, one row appended to bench/results/max-context-237.txt
uv run python check_max_context.py --ctx 196608 --kv k4 --spec mtp \
    [--dflash FILE] [--tokens N] [--generate N]

# CPU-only tests (no GPU, no ROCm; what CI runs, .github/workflows/ci.yml)
cmake -S engine/tests -B engine/build-tests && cmake --build engine/build-tests -j
ctest --test-dir engine/build-tests --output-on-failure   # repack round trip, GGUF parser, tokenizer, JSON + chat
cd tools && uv run ruff check . && uv run python -m pytest tests -q   # decoders vs gguf-py
uv run python check_doc_math.py ../docs/*.md ../PLAN.md        # math GitHub would mangle

# regenerating the golden dump (CPU backend, needs a llama.cpp build)
tools/native/build.sh <llama.cpp-dir> && tools/native/dump_tensors ...   # also builds dump_mtmd_logits
```

### `omph-run` options and environment switches

| option | effect |
|---|---|
| `--gemv` | decode with the fused GEMVs on repacked weights: the fast path. Only effective with `--generate`; a prefill-only run stays on the f16 + GEMM path |
| `--generate N --gen-out FILE` | greedy-decode N tokens after the prompt, ids to FILE |
| `--gen-logits FILE` / `--gen-force FILE` | write each decode step's logits (N - 1 rows) / decode the tokens of FILE instead of the greedy ones: decode-step comparisons between KV settings or kernels (#138) |
| `--last-logits` / `--logits-tail N` | write only the last row / the last N rows of logits (long prompts) |
| `--tokens N` | use only the first N prompt tokens |
| `--chunk N` | prefill chunk (default 512, or the prompt): the per-forward token count, as `omph-server --chunk`; the activation and logits buffers are allocated for it, so a bigger one costs VRAM (#446) |
| `--trace-dir DIR` | dump every layer's output (one-chunk prompts only) |
| `--dflash FILE` | speculative greedy decode with the DFlash2 drafter .omph (#245): 7 drafts per step, the MTP block not loaded; output identical to plain greedy |
| `--draft-mtp K` | speculative greedy decode with K MTP drafts per step (#124, #126); output identical to plain greedy, bit for bit (#161). K = 3 is the measured best (1.8-2.4x the plain decode); costs +0.5 GB VRAM (MTP block + alternate delta-net state) |
| `--mtp` / `--mtp-out FILE` | load the MTP block (needs `--gemv --generate`) / write two chained drafts' logits after the prompt (validation) |
| `--draft-oracle FILE [--draft-k K] [--draft-corrupt N]` | speculative greedy decode with drafts from a token file (a plain greedy run's `--gen-out`), every N-th draft corrupted: validates the verification + rollback (#122); the output must equal the plain greedy run |

The `OMPH_*` switches are parsed once, in `engine/src/runtime/options.{hh,cc}` (the authoritative list). Defaults are what the engine runs; ablations give wrong results with valid timings.

| variable | kind | effect |
|---|---|---|
| `OMPH_TIMING` | diagnostics | VRAM after load, per-step `step gpu` / `step wall` |
| `OMPH_PHASES` | diagnostics | per-phase GPU totals; its ~460 events per step add ~2.6 ms, so never measure the step with it (#100) |
| `OMPH_CHECK_FINITE` | diagnostics | every forward's logits rows scanned for NaN / Inf and the run stopped, naming the row and the token id (#315): a non-finite logit otherwise becomes a token, and the device and host argmax disagree about NaN |
| `OMPH_TEST_BAD_SIDE=N` | diagnostics | swap the side stream the calibration rejected back in after N decode steps: exercises the #144 watchdog |
| `OMPH_TEST_MROPE=swap\|flat` | ablation | image positions with h and w exchanged, or 1D: must score worse in `check_vision.py` (#160) |
| `OMPH_TEST_Q8ACT=B` | ablation | every prefill GEMM's input quantized to int8 in blocks of B along k (one amax / 127 scale each, llama.cpp's q8_1 at B = 32) and back: an int8 GEMM's numerics, for its KL (#213) |
| `OMPH_SPEC_CHECK` | diagnostics | check every speculative rollback: the replay bit-exact against `gdn_step`, the FP16 ring restored (slow) |
| `OMPH_TRACE_ALLOC` / `OMPH_TRACE_F16` / `OMPH_TRACE_STAGE` | diagnostics | f16-scratch allocations / matmuls falling back to the f16 path / f16 staging and cache hits |
| `OMPH_KV_F32` | KV | exact f32 cache in VRAM (reference) |
| `OMPH_KV_HOST` | KV | exact f32 cache in pinned host RAM (long-context reference); each layer's cache is staged into VRAM, in a pair of buffers of its own when one fits (`OMPH_HOST_STAGE_MIB`), so a call uploads only the rows it adds: 49 vs 127 ms per step at 16k, 20 vs 24 ms/token speculating at 2.6k, bit-identical either way (#316/#318, `bench/results/host-kv-stage-316.txt`). The pairs all fit to ~35k rows (~4.4 GiB of budget, 8 KB per row per layer); above that the fallback layers re-upload their whole prefix, ~4.6 µs per context row per step (16 layers x 8 KB = ~28 GB/s of PCIe), and `OMPH_KV_F32` fits to ~33k and is the better reference below that (#316, `bench/results/host-kv-pairs-316.txt`) |
| `OMPH_HOST_STAGE_MIB=N` | KV | VRAM `OMPH_KV_HOST` may use for the per-layer staging pairs (0, the default: what is free once everything else is allocated, leaving 512 MiB; negative: the shared buffer only, the pre-#318 behaviour) |
| `OMPH_KV_K4` | KV | K in V's Q4 format too (#81, experiment) |
| `OMPH_KV_K4_LAYERS=i,j,...\|none` | KV | K4 on those attention layers (0-15), the rest Q8. Default: 2, 4, 5, 6, 7, 9, 11, 15, the least sensitive ones (#175, PLAN.md §13.5, `bench/results/k4-per-layer-175.txt`); `none`: K8 everywhere (the pre-#175 cache) |
| `OMPH_KV_WINDOW=N` | KV | every query reads its last N keys exactly from an FP16 ring of N + 63 slots (default 512, 0 = off; #161, #318; 63 since #450, so a 32-row chunk's queries each keep their own window) |
| `OMPH_KV_STREAM` | KV | #409: mirror the quantized cache into pinned host RAM row for row, in the device layout (the authoritative copy). With `OMPH_KV_STREAM_MIB=0` (the default) the device cache stays complete and the store is a dead copy whose only witness is bit-identity; with a budget the store becomes the history and the device keeps the resident prefix plus the write staging. Needs the quantized cache (`OMPH_KV_F32` / `OMPH_KV_HOST` refuse it); the FP16 ring and the MTP block's window stay device-side. `OMPH_TIMING` then also prints, per step, what the staged attention copied (`kv stream: staged N rows / X MiB in G group calls`) |
| `OMPH_KV_STREAM_MIB=N` | KV | #409 step 3: how much VRAM the quantized KV may use. The device keeps the first R rows (R from N, rounded down to whole key chunks), rows at or beyond R are published to the store and streamed back a group of key splits at a time (~0.9 µs per streamed stack row per step). Requires `OMPH_KV_STREAM`; 0 (default): the whole context resident (`bench/results/kv-stream-409-decode.txt`). **The prompt must fit R**: a prefill chunk cannot read streamed rows yet, and it is not a wiring gap — the staged path keeps one partial per (token, head, key split), which for a 512-token chunk at 24 splits is 304 MB against the 12.9 MB the work buffer holds, and the count grows with the context's splits; a streamed prefill needs a resumable accumulate first (#409 step 5), so a chunk past R fails with a clear error |
| `OMPH_KV_STREAM_CHECK` | diagnostics | after every mirror write, read the same rows back from the device and compare them, stopping at the first difference. Catches a copy that failed or an offset that ran past the store; a wrong-but-in-bounds offset is written and read by the same arithmetic, so step 3's attention is the content witness (doubles that write's traffic) |
| `OMPH_FA_RT1=N` | A/B | #450 follow-up: the prefill attention takes the *one-row-tile* shape (the grid doubles) below N query rows. Measured in `omph-attn-bench`: -12..17 % at 16-64 rows, +51..62 % from 128 up (where the shared K/V staging of two row tiles wins), and **bit-identical output** (the per-query key order does not change). Default 64; 0: always two row tiles. The agent turn through the server: -4.4 % of its prefill at 60k, -6.0 % at 100k (`bench/results/attn-rt1-450b.txt`) |
| `OMPH_ATTN_SHORT_TOKENS=N` | decode/prefill | #450: a prefill chunk of N rows or fewer runs as groups of 8 through the decode path's fixed key splits instead of the flash kernel, whose grid is one workgroup per 32 rows (a 32-token turn at 60k costs 4.6 ms per layer, against 35 µs/token at 512 rows). Default 32: the agent-turn prefill drops 12.7 % at 60k and 16.1 % at 100k, 2.9 % at 25k (`bench/results/attn-short-chunk-450.txt`); the KL against the flash path is 0.00004 nats mean, top-1 100 % (10-40x inside the KV budget). A 64-row chunk measured *slower* (the splits re-read the cache per 8-row group). 0: the flash path |
| `OMPH_ATTN_SPLIT_GROUPS=N` | A/B | #409 step 2: the quantized decode / verification attention runs its fixed key splits in N groups, each staged into a buffer of its own (`attention_gqa_range` + `kbase`) before its call, merging at the end; the partials keep their global split indices, so the result is bit-identical to the single call (`bench/results/kv-stream-409-splits.txt`). 0/1: the single call. The rows still come from VRAM; step 3 points the staging at the host store |
| `OMPH_OVERLAP` | A/B | a side stream for sibling GEMVs (#71); off by default since #189 (the persistent-warp GEMVs fill the GPU alone: 44.2 vs 44.9 ms per step, and a side stream the calibration keeps could cost ~9 ms). With it on, the runner times the overlap at load and drops a side stream that loses to running in order (#132), and re-times it when single-token steps turn 1.35x slower during the run (#144; `OMPH_TIMING` prints both) |
| `OMPH_NO_B4` | A/B | no NT = 2..4-token GEMVs (verifications, short `--gemv` prefills): one launch per token |
| `OMPH_SPEC_POINTMASS` | A/B | sampled decoding: MTP drafts stay the drafter's argmax kept with p(x) instead of sampling from the MTP distribution q and accepting with min(1, p/q) (#394; DFlash2 and n-gram drafts are point masses either way: #451 measured the sampled alternative for the DFlash2 lattice - prose accepted 30.7 % against 25.7 %, +12.5 % t/s, while the edit scenarios moved to different texts with nothing to gain - so the point mass stays, `bench/results/dflash-sampled-451.txt`) |
| `OMPH_NO_GROUP` | A/B | the sibling GEMVs of one input (gate + up, qkv + gate, q + k + v) as separate launches instead of one grouped launch (#214; 1..16 tokens since #255) |
| `OMPH_MOE_LAYER_LRU` | A/B | the expert cache's 32 LRU slots per layer, each layer's own, instead of one pool per expert layout (#550: the slots go to the layers whose recent picks claim them; host reads 6.83 -> 6.34 % on code, 2.62 -> 2.19 % on Italian prose, tokens identical) |
| `OMPH_MOE_NO_ROWS` | A/B | a MoE verification (2..16 tokens) per (token, expert) slot, each expert read once per token, instead of grouped by expert, each chosen expert read once per block (#551; bit-identical either way: 16-token blocks 115 -> 65 ms) |
| `OMPH_MTP_WINDOW=N` | decode | the MTP block keeps 16 sink positions plus its last N..2N in its KV and a prompt fills only those (default 16384; 0: the whole context; #171): -150 MiB of VRAM at a 128k context, output unchanged, drafts at 100k from -1.6 % (code) to +7 % (prose) ms/token; contexts up to 2N + 16 unaffected |
| `OMPH_MTP_QSA=1` | A/B | the MTP layer runs its own indexer over its cache (only while the cache is unwindowed, contexts <= 2*OMPH_MTP_WINDOW + 16); **measured, not adopted**: at 12,429 tokens 30.6 ms/token and 4/15 drafts against the dense drafter's 24.8 and 5/12, and at <= 512 tokens every block is selected so it only adds the indexer work (#573) |
| `OMPH_DRAFT_VOCAB=N` | decode | MTP drafts take their argmax, and DFlash2 its top-16 candidates (#245), over the first N token ids (default 98304; 0 = the whole head; N is rounded down to a multiple of 16, the head tile's height, #340) while the recent text stays inside them, the whole head otherwise (#217): output unchanged, ~3-7 % faster speculative decoding in English and code |
| `OMPH_NGRAM=0` | decode | no n-gram (prompt lookup) drafts: by default, when the 4..8-gram ending at the next token occurred before, the tokens that followed it (up to 15) are the step's drafts instead of MTP / DFlash2's (#199): output unchanged, 1.3-2.6x faster on edits and quotes of the context |
| `OMPH_SPEC_ROWS=N` | A/B | #454: the verification's row budget (drafts + 1, default 16). 32 measured **3.4x slower per token** on the edit chains (251 -> 73 t/s at edit-cc) with bit-identical output: the tile GEMV tops out at NT=16 (#255) so 32 rows are two weight passes, and the tile GEMM wastes its 128-token workgroup. It only pays with NT=24/32 GEMV variants (the issue's step 1), which do not exist (`bench/results/spec-budget-454.txt`). On the MoE model a block over 16 rows diverged from greedy before #555 (its router and experts took the prefill's batched path); since #555 it runs the decode-shaped path up to 32 rows, bit-identical, but costs more per row (16 / 24 / 32 rows: 3.94 / 4.81 / 4.56 ms per token, `bench/results/moe-wide-verify-555.txt`) |
| `OMPH_NGRAM_MIN=N` | decode | the fewest n-gram drafts that replace the model drafter's (default 4) |
| `OMPH_DFLASH_KEEP=P` | decode | DFlash2 drafts position n only while the measured chance that drafts 1..n are all kept is >= P (default 0.12), choosing the *block length* of the step (#416: the rows the drafts are not worth never run; every 8th step drafts all, #245) |
| `OMPH_DFLASH_PROBE=1` | diagnostics | #452: one `dfl_probe` line per verified block whose chain was rejected - the selector's second-best successor next to the chain's pick, its margin, and the target's token at the rejection. `uv run python tools/dflash_tree_probe.py probe.log` turns a run into P(target = candidate #2 \| rejected) per position (1/171 greedy: the draft tree is closed with this number, `bench/results/dflash-tree-452.txt`) |
| `OMPH_DFLASH_FULL_INJECT=1` | A/B | the drafter's prefill injection over every prompt row again, as before #449; the default projects only the rows its 2048-row ring can still hold when the prompt ends (-0.6 % of a 4k `--dflash` prefill, -0.2 % at 32k, tokens identical; `bench/results/dflash-prefill-inject-449.txt`) |
| `OMPH_DFLASH_PMIN=P` | decode | DFlash2 drafts stop where the selector's best candidate has softmax probability < P (default 0: off; llama.cpp's p_min, measured useless here) |
| `OMPH_DFLASH_BLOCKS=2` | decode | chain two *trained* 7-mask blocks, the second conditioned on the first through the drafter's ring (#433): **measured, not adopted** - the second block's positions accept 0.54/0.36/0.25 against the single block's 0.78/0.63/0.59, 6.61 vs 5.30 ms/token on prose (`bench/results/dflash-cascade-433.txt`); off by default, kept as the control |
| `OMPH_DFLASH_WINDOW=N` | decode | the drafter's attention window, overriding the model's `dflash.attention.sliding_window` (2048): the attention reads fewer ring rows (its cost scales with the ring's occupancy, 1.34 ms/step at 2048 against 0.29 at 283). **Default 1792**, which measured >= the trained 2048 on every text tried (ms/token, 384 tokens, `bench/results/dflash-window-417.txt`): edit 4.81 vs 5.14, repetitive 5.71 vs 5.87, code2k 6.06 vs 6.08, wiki16k 6.52 vs 6.54, prose unchanged. `0`: the model's own value; 1024 wins more on local text (code2k 5.72, repetitive 5.52) and loses badly where the context is far back (file edit 8.04) |
| `OMPH_DFLASH_MASKS=N` | decode | DFlash2 drafts N masks per step (1..15). **Default 15**, the cap: with the 1792 window below it measured >= 11 everywhere tried (ms/token, 384 tokens: prose 5.11 vs 5.30, edit 4.76 vs 4.81, code2k 6.06 vs 6.05, repetitive 5.70 vs 5.71; `bench/results/dflash-window-417.txt`). At the trained 2048 window 11 was better on code (-5 % for 15) - the two settings interact, and 7 is the trained `block_size - 1`; output unchanged |
| `OMPH_NO_SWIGLU_GEMM` | A/B | prefill: the FFN's up GEMM writes f32 and `swiglu_f16` runs after it, instead of SwiGLU in the up GEMM's epilogue (#221; bit-identical either way) |
| `OMPH_GEMM_MIN=T` | A/B | `--gemv` runs of T+ tokens (prefill chunks) take the GEMM path (default 16, the measured crossover with the fused GEMM; #129, #141) |
| `OMPH_NO_FUSED_GEMM` | A/B | dequantize each weight to f16, then the GEMM, instead of the fused dequant + WMMA GEMM (#141) |
| `OMPH_STAGE_MIB=N` | A/B | f16 weights staged for the GEMM in row slices of ~N MiB (default 20, cache-resident; 0 = whole tensors; #129, #132) |
| `OMPH_ATTN_DEC_SCALAR` | A/B | decode / verification attention on the scalar kernel instead of the WMMA one (#169) |
| `OMPH_ATTN_SCALAR` | A/B | prefill attention on the scalar kernel instead of the WMMA one (#97) |
| `OMPH_GDN_EXACT` | A/B | prefill delta rule per token (bit-identical to decode) instead of the chunked WY form (#240: f16 WMMAs, KL 0.0002-0.0005 vs exact, ~3 % faster prefill); verifications always run the exact rule |
| `OMPH_GDN_SERIAL` | A/B | a multi-token delta rule in one launch (one workgroup per head) instead of the token-parallel form (#96) |
| `OMPH_NO_BF16_GEMV` | A/B | BF16 weights through the f16 path |
| `OMPH_NO_F16_CACHE` | A/B | re-convert f16-path weights on every call |
| `OMPH_HOST_ARGMAX` | A/B | greedy argmax on the host instead of the device (#102) |
| `OMPH_SKIP_ATTN` / `OMPH_SKIP_FFN` / `OMPH_SKIP_BLOCKS` | ablation | no attention / no FFN / no blocks at all |
| `OMPH_SKIP_GEMV` / `OMPH_SKIP_GEMV_TYPE=T` / `OMPH_SKIP_STAGE` | ablation | no fused GEMVs / none of GGUF type T / no f16 + GEMM matmuls |

`omph-gemv-bench <model> --all-of-type T [--nt N] [--gemm T]`, `--merge-type T` (#203: the sibling GEMVs of type T as separate launches vs one launch on their concatenated rows), `--group [--nt N]` (#214, #255: every sibling group as separate launches vs one `gemv_group` launch at N = 1..16 tokens, outputs compared) times every tensor of a GGUF type back to back (1 s warm-up; `--nt N`: the N-token verification kernels, #63, 2..16 (one pass for the tile types IQ3_S, IQ3_XXS, IQ4_XS, Q4_K, IQ2_S, Q2_K, IQ2_XS, IQ2_XXS, Q6_K, IQ1_M, #178, #244, #253, #258, #275; the 1..4-token bodies back to back for the others); `--multi` (without `--nt`): each token of an N-token call against the 1-token call; `--gemm T`: the prefill's fused dequant + WMMA GEMM on T tokens, with its TFLOPS, #208); it reads two switches of its own: `OMPH_BENCH_STREAMS=N` (alternate launches over N streams) and `OMPH_OCCUPANCY` (print the occupancy probe).

## Working agreements

- PLAN.md is the source of truth for architecture; deviations are proposed in an issue first.
- A special-token string in *text* (a message, a tool result, a file) stays text since #292: the
  rendering is split into the template's structure (parsed for special tokens) and the request's own
  strings (not), and the server, `omph-generate` and `omph-tokenize --chat-ids` tokenize each part
  with its own rule. Never join the two back into one string before tokenizing. Since #344 the
  tokenizer is called once on the joined text with a per-byte mask (structure: specials parsed;
  request strings: none, user-defined added tokens included), so the pre-tokenizer is not cut at
  the segment boundaries. Plain tokenization (`omph-tokenize` on text, `encode()`) keeps llama.cpp's
  rule: a user-defined added token is parsed even with `--no-parse-special`, a control one is not.
- Every performance claim comes with a measurement following PLAN.md §17 (fixed conditions, median of ≥5 runs, results in `bench/`).
- "Done" means: tree builds, the CPU tests and CI pass, the relevant GPU checks of "Entry points" pass, results reported as measured — never claimed untested.
- Keep each change scoped to its issue; keep refactors separate from features.
