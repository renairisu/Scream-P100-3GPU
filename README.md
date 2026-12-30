# Scream P100 — 3-GPU P100 workload

A **3-card Tesla P100 16 GB** engine workspace, forked from [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100).

**Working 3-card engines: Mistral 5 Nano (`m5n` / `engine-m5n/`) and Muse Glimmer 1.5 30B (`mg` / `engine-mg/`).** The other engines from upstream are included unchanged as two-card/other-card builds; the compatibility table below is where we track and fill in the 3-card ports as they land.

## Test rig

- **GPUs:** 3× NVIDIA Tesla P100-PCIE-16GB (`sm_60`), 16 GB HBM2 each.
- **PCIe 3.0:** two GPUs at **x16**, the third at **x8** (our test setup). No NVLink; P2P runs through the host bridge (PHB), measured ~5.4 GB/s between cards; both engines can fall back to mapped host memory (`M5N_XCHG=host` / `MG_XCHG=host`).
- **NUMA:** all three GPUs and their host threads are on **NUMA node 0**.
- **Host:** Intel Xeon E5-2680 v4 (28 threads), **125 GiB RAM**. Model files are stored on local disk, outside git.
- **Toolchain:** CUDA 12.9 (`sm_60`), `g++-13`, Linux. Performance below was measured at **125 W per card** (250 W max).

## Models and engines compatibility

| Engine | Model(s) | 3-card P100 | Writing | Reading | Context | RAM / VRAM notes |
|---|---|---:|---|---|---|---|
| **`m5n`** (`engine-m5n/`) | **Mistral 5 Nano** 95.2B MoE, MXFP4 | ✅ Working | **159–168 tok/s** code (warm MTP drafts); 107 tok/s first cold reply; 131 tok/s raw warm | **1,436 tok/s** (10k tokens, FP16); 924 tok/s FP32; 1,363 tok/s (20k server) | up to 1M | ~60 GiB free host RAM (measured ~58–62 GiB live); VRAM budget in `engine-m5n/README.md` |
| **`mg`** (`engine-mg/`) | **Muse Glimmer 1.5** 30B dense, Q4_K | ✅ Working | **~60 tok/s** raw; **83–131 tok/s** with DFlash 2 drafts (server chat; 116 tok/s first reply) | **~360 tok/s** (3.6k tokens); 268–322 tok/s (118–882-token prompts/turns) | up to 1M (262k tested through server) | ~16 GiB free host RAM; ~5.1–7.4 GiB VRAM/card depending on context + 0.80 GiB drafter; Q4_K only (Q4_K_M has Q6_K); CPU vision default (GPU vision ~2.2 GiB fits on a card up to ~512k context) |
| `q4e` (`engine-q4e/`) | Qwen4-35B-A3B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 768k upstream | upstream two-card; port later |
| `hy41` (`engine-hy41/`) | Hy4.1 flash 220B, INT4 + Engram | 🚧 Planned | TBD (3-card) | TBD (3-card) | 512k upstream | **Engram table lives on SSD, not RAM**; upstream two-card |
| `ds4` (`engine-ds4/`) | DeepSeek V4 Flash 284B / V4.1 Flash 552B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 64k+ upstream | Engram/table on SSD, not RAM; upstream two-card test build |
| `ink2` (`engine-inkling2/`) | Inkling 2 Mini 26B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 256k/512k upstream | upstream two-card / one-card |
| `strata-split-2` (`engine/`) | Qwen3.8-Flash-Next 125B / Edge0-145B | 🚧 Planned | TBD (3-card) | TBD (3-card) | 512k upstream | upstream two-card |

- Status key: ✅ 3-card engine working · 🚧 not yet ported (upstream engine stays two-card) · `TBD (3-card)` will be filled when each port is tested.
- Future rows should include the model, split design, measured writing/reading speed, context limit, RAM/VRAM/SSD requirements, and status.

## 3-card engines

### Mistral 5 Nano 95B MoE (`engine-m5n`)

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

### Muse Glimmer 1.5 30B dense (`engine-mg`)

All 52 layers run over all three P100s: dense FFN width 19,968 splits exactly (6,656 columns/card); 32 query heads split 16 / 8 / 8 in 16 query-head slots/card (cards 1 and 2 zero-pad their extra 8 heads), with KV head 0 on card 0 and KV head 1 on cards 1 and 2; Wo input columns are padded to match; output vocabulary splits 67,360 / 67,360 / 67,328 rows (padded row size 67,360). Wo and Wdown partials exchange through per-source P2P inboxes and are added in card order (0, 1, 2), so every card keeps the same hidden state bit for bit. DFlash 2 drafter, snapshots and conversation parking are 3-card too. The model weights fit in ~5.1 GiB/card; a full 262k context + drafter uses ~8.8 GiB/card, leaving ~7.4 GiB/card free for the vision projector or larger contexts.

| Muse Glimmer speed (production build, 125 W/card) | Result |
|---|---:|
| Model load (Q4_K, 3 cards) | ~10 s page-cache warm · ~45 s first cold load |
| Reading 3.6k-token prompt (chunks of 1024) | **360 tok/s** |
| Reading 882-token prompt (halves default) | **322 tok/s** (256 tok/s with `MG_HALVES=0`) |
| Server prompt read (645 / 118 tokens) | **315 / 268 tok/s** |
| Writing without drafts / with DFlash 2 drafts (server) | **~60–62 tok/s** raw · **83–131 tok/s** (116 tok/s first reply) |
| VRAM per card, ctx 262,144, Q4_K | 7.36 GiB target + 0.80 GiB drafter |

- Reading is ~17% slower than the upstream two-card engine on the same 3.6k-token length: each partial is copied to two peers instead of one, and the padded query-head slots keep 16-head QKV/Wo work on cards 1 and 2. Raw writing is ~15–20% faster than the two-card 52 tok/s.
- Verified across paths: chunk, window, one-token, halves, `MG_XDMA=0`, `MG_LR=0` and `MG_XCHG=host` all produce the same greedy reply; drafting produces the same tokens as no drafts; server chat, streaming, sampling, tool call and vision tested; conversation back/parking test passed 7/7 same replies.
- The engine loads the Q4_K GGUF; the Q4_K_M file contains Q6_K tensors this engine does not support.
- Vision: the CPU encoder is the default. The GPU projector (`mg_vis`, CUDA build `mg_vis-gpu`) needs ~2.2 GiB on one card and fits comfortably beside the engine at 262k–512k context; set `MG_VIS_GPU_DEVICE=2` to put it on card 2 beside the engine (default is device 3 for a machine with an extra GPU).

## RAM and VRAM budget

### Mistral 5 Nano (host RAM)

| Item (Mistral 5 Nano) | RAM |
|---|---:|
| Pinned expert slices, 3 cards × 17.3 GiB (with MTP head) | **51.9 GiB** |
| Token table copy + runtime buffers/staging | ~5–8 GiB |
| Picture encoder from first picture (BF16 mmproj) | ~3.4 GiB |
| Conversation parking (default `M5N_PARK_MIB`) | up to 8 GiB (keeps 6 GiB free) |
| K/V rows past 128k positions in page-locked RAM (8 KB/position) | 2.1 GiB @256k · 4.3 GiB @512k · 6.4 GiB @768k · 8.6 GiB @1M |

- **64 GiB free RAM** minimum for short contexts without pictures/parking; **72 GiB** with pictures/few parked chats; **96 GiB** comfortable; **128 GiB** for long contexts (512k–1M) with parking and pictures. Our rig has 125 GiB and uses ~58–62 GiB while serving short contexts.
- `M5N_MTP=0` drops expert slices to 16.7 GiB per card (~50.1 GiB total, ~1.8 GiB saved overall).
- Model files are not in git (~57 GiB on disk: NemoChonk shards, BF16 mmproj, MTP head).

### Muse Glimmer 1.5 (host RAM + per-card VRAM)

| Item (Muse Glimmer) | Footprint |
|---|---:|
| Host RAM (token table copy + runtime buffers, no pinned experts) | ~3–6 GiB |
| Conversation parking (default `MG_PARK_MIB`) | up to 8 GiB (capped at a quarter of free RAM) |
| CPU picture encoder (`mg_vis`, from first picture) | ~3–4 GiB host RAM |
| Target weights on each card (Q4_K) | ~5.1 GiB VRAM |
| Target K/V on each card (13 global layers, f16) | +1.62 GiB per 262k context |
| DFlash 2 drafter on each card | 0.80 GiB VRAM (1.8 GiB GGUF on disk) |
| Model files on disk (target Q4_K + drafter + mmproj) | ~15 + 1.8 + 3.6 GiB (not in git) |

VRAM per card at 262k context (measured, target + drafter): **~8.8 GiB used, ~7.4 GiB free**. Estimates with linear K/V growth:

| Context | Target + drafter per card | Free per card | GPU vision (~2.2 GiB, on one card) |
|---|---:|---:|---|
| 262,144 (measured) | ~8.8 GiB | ~7.4 GiB | ✅ comfortable |
| 524,288 (estimated) | ~10.4 GiB | ~6.0 GiB | ✅ fits |
| 1,048,576 (estimated) | ~13.7 GiB | ~2.7 GiB | ⚠️ tight / not recommended |

- **Muse Glimmer host RAM:** no pinned expert slices, so much lighter than Mistral: ~16 GiB free RAM is recommended for engine + parked chats, ~32 GiB comfortable with CPU pictures and parking.
- **Model files are not in git.** Weights are kept locally; only source code, build scripts and documentation are tracked.
- **Engram models:** neither current engine has an Engram table. If we port a model that has one (e.g. future Hy4.1/DeepSeek), put the Engram table on **SSD** (mmap/tiered/streamed), not in RAM; the RAM budgets above assume no Engram in RAM.
- **Build RAM:** both `build.sh` scripts refuse to start under **30 GiB free** and stop if available drops under **20 GiB**; the sm_60 builds enable `sassfix`/`sassperm` by default.

## Build

```bash
export CUDA=/path/to/cuda-12.9   # CUDA 12.x with sm_60 support
export PATH="$CUDA/bin:$PATH"
export CXX=g++-13
bash engine-m5n/build.sh          # -> engine-m5n/m5n; log in engine-m5n/m5n.log
bash engine-mg/build.sh           # -> engine-mg/mg; log in engine-mg/mg.log
```

The binaries and logs are gitignored.

## Run a server

Both engines expose an OpenAI-compatible server over the same line protocol and accept the usual llama-server-style flags. Place model files locally (not in git; Mistral has `scripts/fetch_nemochonk.py` for the NemoChonk files), build the tokenizer helper, and start the engine's `serve/run_server.sh` with paths for your machine:

```bash
# Mistral 5 Nano: M5N_BIN=engine-m5n/m5n M5N_TOK=/path/to/m5n_tok \
#   bash engine-m5n/serve/run_server.sh --model /path/to/MODEL.gguf \
#   [--mmproj /path/to/mmproj.gguf] [--chat-template-file ...] --host 0.0.0.0 --port 8080 -c 131072

# Muse Glimmer 1.5: MG_BIN=engine-mg/mg MG_TOK=/path/to/m5n_tok \
#   bash engine-mg/serve/run_server.sh --model /path/to/Muse-Q4_K.gguf \
#   [--drafter /path/to/dflash.gguf] [--mmproj /path/to/mmproj.gguf --vis /path/to/mg_vis] \
#   --host 0.0.0.0 --port 8080 -c 262144
```

`run_server.sh` starts the engine and tokenizer, enables fp16/optimized chunk reads on sm_60 where available, and serves the OpenAI API plus the web UI at `http://HOST:PORT/` (`--no-webui` for API-only). Tokenizer and vision helper build instructions are in [`engine-m5n/README.md`](engine-m5n/README.md) and [`engine-mg/README.md`](engine-mg/README.md).

Useful switches:

- **Mistral (`engine-m5n`):** `M5N_CHUNK` (4096), `M5N_PF_HALF` (auto → 1 on sm_60; 0 = FP32), `M5N_MTP` (1; 0 disables MTP), `M5N_LOOKUP` (3; 0 off), `M5N_XCHG=host`, `M5N_KVRAM` (1), `M5N_PARK_MIB` (8192), `M5N_STATE_SAVE` / `M5N_STATE_LOAD`, `M5N_GPU_INDICES` (`0,1,2` for telemetry). Full list in [`engine-m5n/README.md`](engine-m5n/README.md).
- **Muse (`engine-mg`):** `MG_CHUNK` (1024), `MG_HALVES` (1), `MG_XDMA` (1), `MG_LR` (1), `MG_PARK_MIB` (8192), `MG_SNAPS` (3), `MG_READ_POWER=185:1024`, `MG_XCHG=host`, `MG_DRAFTER` / `--drafter`, `MG_VIS_GPU_DEVICE` (extra GPU device for `--vis-gpu`; 2 to share card 2 with the engine). Full list in [`engine-mg/README.md`](engine-mg/README.md).

## Status / roadmap

- [x] 3-card `engine-m5n` for Mistral 5 Nano (all layers, MTP, vision, parking/snapshots, P2P exchange).
- [x] 3-card `engine-mg` for Muse Glimmer 1.5 30B (dense split, DFlash 2 drafter, snapshots/parking, P2P exchange).
- [x] CUDA sm_60 build with sassfix/sassperm; 3-card server, web UI and telemetry.
- [ ] Port `q4e`, `hy41`, `ds4`, `ink2`, `strata-split-2` to 3 cards and fill in their table rows.
- [ ] 3-card Engram/SSD-tier support for future Engram models.

Fork of [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100); upstream two-card engines and history remain there.
