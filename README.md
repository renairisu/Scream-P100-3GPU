# Scream P100 — 3-GPU P100 workload

A **3-card Tesla P100 16 GB** engine workspace, forked from [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100).

**Working 3-card engines: Mistral 5 Nano (`m5n` / `engine-m5n/`) and Muse Glimmer 1.5 30B (`mg` / `engine-mg/`).** The other engines from upstream are included unchanged as two-card/other-card builds; the compatibility table below is where we track and fill in the 3-card ports as they land.

## Test rig

- **GPUs:** 3× NVIDIA Tesla P100-PCIE-16GB (`sm_60`), 16 GB HBM2 each.
- **PCIe 3.0:** two GPUs at **x16**, the third at **x8** (our test setup). No NVLink; P2P runs through the host bridge (PHB), measured ~5.4 GB/s between cards; `M5N_XCHG=host` falls back to mapped host memory.
- **NUMA:** all three GPUs and their host threads are on **NUMA node 0**.
- **Host:** Intel Xeon E5-2680 v4 (28 threads), **125 GiB RAM**; model files ~57 GiB on disk.
- **Toolchain:** CUDA 12.9 (`sm_60`), `g++-13`, Linux. Performance below was measured at **125 W per card** (250 W max).

## Models and engines compatibility

| Engine | Model(s) | 3-card P100 | Writing | Reading | Context | RAM / notes |
|---|---|---:|---|---|---|---|
| **`m5n`** (`engine-m5n/`) | **Mistral 5 Nano** 95.2B MoE, MXFP4 | ✅ Working | **159–168 tok/s** code (warm MTP drafts); 107 tok/s first cold reply; 131 tok/s raw warm | **1,436 tok/s** (10k tokens, FP16); 924 tok/s FP32; 1,363 tok/s (20k server) | up to 1M | ~60 GiB free RAM (measured ~58–62 GiB live); see RAM budget |
| `q4e` (`engine-q4e/`) | Qwen4-35B-A3B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 768k upstream | upstream two-card; port later |
| `hy41` (`engine-hy41/`) | Hy4.1 flash 220B, INT4 + Engram | 🚧 Planned | TBD (3-card) | TBD (3-card) | 512k upstream | **Engram table lives on SSD, not RAM**; upstream two-card |
| `ds4` (`engine-ds4/`) | DeepSeek V4 Flash 284B / V4.1 Flash 552B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 64k+ upstream | Engram/table on SSD, not RAM; upstream two-card test build |
| **`mg`** (`engine-mg/`) | **Muse Glimmer 1.5** 30B dense, Q4_K | ✅ Working | **~60 tok/s** raw; **83–131 tok/s** with DFlash 2 drafts (server chat; 116 tok/s first reply) | **~315–322 tok/s** (chunks of 1024; 882-token read 322 tok/s; 118–645-token turns 268–315 tok/s) | up to 1M (262k tested through server) | ~5.1–7.4 GiB VRAM/card depending on context (7.36 GiB at 262k + 0.80 GiB drafter); Q4_K only (Q4_K_M has Q6_K); CPU vision (no spare GPU) |
| `ink2` (`engine-inkling2/`) | Inkling 2 Mini 26B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 256k/512k upstream | upstream two-card / one-card |
| `strata-split-2` (`engine/`) | Qwen3.8-Flash-Next 125B / Edge0-145B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 512k upstream | upstream two-card |

- Status key: ✅ 3-card engine working · 🚧 not yet ported (upstream engine stays two-card) · `TBD (3-card)` will be filled when each port is tested.
- Future rows should include the model, split design, measured writing/reading speed, context limit, RAM/SSD requirements, and status.

## Current 3-card engine: Mistral 5 Nano

All layers run over all three P100s: GDP heads 8/8/8; MQA query heads 6/5/5 in 6 padded slots (K/V and indexer on every card); dense FFN 4,096 columns/card; shared/routed experts 1,408/1,344/1,344 valid of 1,536 padded columns; `latent_up` 256 columns/card; output vocabulary 88,064/87,040/87,040 rows padded to 88,064. Partial sums exchange through per-source P2P inboxes and reduce in card order. MTP head, vision encoder, parking and snapshots are all 3-card too. Full technical details and switches are in [`engine-m5n/README.md`](engine-m5n/README.md).

| Mistral 5 Nano speed (production build, 125 W/card) | Result |
|---|---:|
| Reading 10,000 tokens (chunks of 2,048) | **1,436 tok/s** FP16 · **924 tok/s** FP32 |
| Server prompt read (20,028 tokens) | **1,363 tok/s** FP16 |
| Writing new code (server, MTP drafts, 256 tokens) | **159–168 tok/s** warm · **148.9 tok/s** warm 464-token · **107 tok/s** first cold 308-token reply |
| Writing prose / raw one-token decode | **143 tok/s** warm / **131 tok/s** warm (no drafts) |
| Model load | **26–34 s** |
| Deep context (132,031 tokens, K/V in RAM) | read at **1,393 tok/s** (94.8 s); state save 0.7 s / load 0.5 s; next turn reused 131,072 tokens + read 972 in 1.75 s |
| Parking return (935 tokens) | **8–9 ms**, then 935 tokens reused |
| Vision (BF16 mmproj) | 988 rows in **3.7 s** warm / 8.6 s first picture including encoder load |

Short cold first replies are slower because missing expert slices are copied from RAM over PCIe. Uniform padding adds ~12.5 % extra expert/attention work; output matches within float error and kernel sweeps keep the same top token / tiny KL across alternate paths. Exact two-card bit-for-bit output is not a goal of the 3-card build. Vision grids with fewer patch rows than cards fall back to the CPU encoder.

## Current 3-card engine: Muse Glimmer 1.5 30B

All 52 layers run over all three P100s: the dense FFN width 19,968 splits exactly (6,656 columns/card); 32 query heads split 16 / 8 / 8 in 16 query-head slots/card (cards 1 and 2 zero-pad their extra 8 heads), with KV head 0 on card 0 and KV head 1 on cards 1 and 2; Wo's input columns are padded to match; the output vocabulary splits 67,360 / 67,360 / 67,328 rows (padded row size 67,360). Partials from Wo and Wdown exchange through per-source P2P inboxes and are added in card order (0, 1, 2), so every card keeps the same hidden state bit for bit. DFlash 2 drafter, snapshots and conversation parking are 3-card too. Vision uses the CPU encoder (the 3-card engine keeps no spare GPU).

| Muse Glimmer speed (production build, 125 W/card) | Result |
|---|---:|
| Model load (Q4_K, 3 cards) | ~10 s page-cache warm · ~45 s first cold load |
| Reading 882-token prompt (halves default) | **322 tok/s** (256 tok/s with `MG_HALVES=0`) |
| Server prompt read (645 / 118 tokens) | **315 / 268 tok/s** |
| Writing without drafts / with DFlash 2 drafts (server) | **~60–62 tok/s** raw · **83–131 tok/s** (116 tok/s first reply) |
| VRAM per card, ctx 262,144, Q4_K | 7.36 GiB target + 0.80 GiB drafter |

- Verified across paths: chunk, window, one-token, halves, `MG_XDMA=0`, `MG_LR=0` and `MG_XCHG=host` all produce the same greedy reply; drafting produces the same tokens as no drafts; server chat, streaming, sampling, tool call and vision tested; conversation back/parking test passed 7/7 same replies.
- The engine loads the Q4_K GGUF (the Q4_K_M file contains Q6_K tensors this engine does not support).

## RAM budget (our measured usage)

| Item | RAM |
|---|---:|
| Pinned expert slices, 3 cards × 17.3 GiB (with MTP head) | **51.9 GiB** |
| Token table copy + runtime buffers/staging | ~5–8 GiB |
| Picture encoder from first picture (BF16 mmproj) | ~3.4 GiB |
| Conversation parking (default `M5N_PARK_MIB`) | up to 8 GiB (keeps 6 GiB free) |
| K/V rows past 128k positions in page-locked RAM (8 KB/position) | 2.1 GiB @256k · 4.3 GiB @512k · 6.4 GiB @768k · 8.6 GiB @1M |

- **64 GiB free RAM** minimum for short contexts without pictures/parking; **72 GiB** with pictures/few parked chats; **96 GiB** comfortable; **128 GiB** for long contexts (512k–1M) with parking and pictures. Our rig has 125 GiB and uses ~58–62 GiB while serving short contexts.
- `M5N_MTP=0` drops expert slices to 16.7 GiB per card (~50.1 GiB total, ~1.8 GiB saved overall).
- **Engram models:** Mistral has no Engram table. If we port a model that has one (e.g. future Hy4.1/DeepSeek), put the Engram table on **SSD** (mmap/tiered/streamed), not in RAM; the RAM budget above assumes no Engram in RAM.
- **Model files are not in git** (~57 GiB on disk: two NemoChonk shards, BF16 mmproj, MTP head). Keep them under `mistral-5-nano/models/`.
- **Build RAM:** `engine-m5n/build.sh` refuses to start under **30 GiB free** and stops if available drops under **20 GiB**; final sm_60 build enables `sassfix`/`sassperm` by default.

## Build

```bash
export CUDA=/path/to/cuda-12.9   # CUDA 12.x with sm_60 support
export PATH="$CUDA/bin:$PATH"
export CXX=g++-13
bash engine-m5n/build.sh          # -> engine-m5n/m5n; log in engine-m5n/m5n.log
bash engine-mg/build.sh           # -> engine-mg/mg; log in engine-mg/mg.log
```

The binary and logs are gitignored.

## Run the Mistral 5 Nano server

Download/verify models into `mistral-5-nano/models/` (NemoChonk shards, BF16 mmproj, MTP head) with:

```bash
python3 scripts/fetch_nemochonk.py mistral-5-nano/models
```

Launch on our layout:

```bash
export Q4E_EXTRA_GGUF="$PWD/mistral-5-nano/models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
export PYTHONPATH="$PWD/mistral-5-nano/pydeps"
export LD_LIBRARY_PATH="$PWD/mistral-5-nano/lib:${LD_LIBRARY_PATH:-}"

PY=python3 \
M5N_BIN="$PWD/engine-m5n/m5n" \
M5N_TOK="$PWD/mistral-5-nano/bin/m5n_tok" \
bash engine-m5n/serve/run_server.sh \
  --model "$PWD/mistral-5-nano/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf" \
  --mmproj "$PWD/mistral-5-nano/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" \
  --chat-template-file engine-m5n/serve/nemochonk.jinja \
  --host 0.0.0.0 --port 8080 -c 131072
```

`run_server.sh` enables FP16 chunk reads on sm_60, MTP drafts, prompt lookup and the Strata web UI at `http://HOST:PORT/`; add `--no-webui` for API-only. `m5n_tok` / `m5n_vis` are local helper binaries; compile instructions are in [`engine-m5n/README.md`](engine-m5n/README.md).

Common switches: `M5N_CHUNK` (4096), `M5N_PF_HALF` (auto → 1 on sm_60; 0 = FP32), `M5N_MTP` (1; 0 disables MTP), `M5N_LOOKUP` (3; 0 off), `M5N_XCHG=host`, `M5N_KVRAM` (1), `M5N_PARK_MIB` (8192), `M5N_STATE_SAVE` / `M5N_STATE_LOAD`, `M5N_GPU_INDICES` (`0,1,2` for telemetry). Full list in [`engine-m5n/README.md`](engine-m5n/README.md).

## Status / roadmap

- [x] 3-card `engine-m5n` for Mistral 5 Nano (all layers, MTP, vision, parking/snapshots, P2P exchange).
- [x] 3-card `engine-mg` for Muse Glimmer 1.5 30B (dense split, DFlash 2 drafter, snapshots/parking, P2P exchange).
- [x] CUDA sm_60 build with sassfix/sassperm; 3-card server, web UI and telemetry.
- [ ] Port `q4e`, `hy41`, `ds4`, `ink2`, `strata-split-2` to 3 cards and fill in their table rows.
- [ ] 3-card Engram/SSD-tier support for future Engram models.

Fork of [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100); upstream two-card engines and history remain there.
