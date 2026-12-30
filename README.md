# Scream P100 — 3-GPU m5n

Three-card **Tesla P100 16 GB** workspace, forked from [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100).

**Current focus:** only **Mistral 5 Nano** (`engine-m5n`, `m5n`) has a working **3-card engine**. All layers, attention, MoE experts, output head, MTP head, vision encoder, parking/snapshots and exchanges run across all three GPUs. The other engines inherited from upstream (`q4e`, `hy41`, `ds4`, `mg`, `ink2`, `strata-split-2`, …) are still their original two-card/other-card builds; porting them to 3 cards is planned for the future.

## Our test rig

- **GPUs:** 3× NVIDIA Tesla P100-PCIE-16GB (`sm_60`), 16 GB HBM2 each.
- **PCIe:** PCIe 3.0 — two GPUs at **x16**, the third at **x8** (our test setup). No NVLink; peer-to-peer copies work through the host bridge (PHB), measured at ~5.4 GB/s between cards. `M5N_XCHG=host` falls back to mapped host memory if P2P is unavailable.
- **NUMA:** all three GPUs and the host threads are on **NUMA node 0**.
- **Host:** Intel Xeon E5-2680 v4 (28 threads), **125 GiB RAM**; model files ~57 GiB on disk.
- **Build/run:** CUDA 12.9 (`sm_60`), `g++-13`, Linux. Measurements below were taken with the cards at the **125 W** power limit (P100 maximum 250 W).
- The machine-specific launchers `start.sh` and `start-250w.sh` are kept locally and are gitignored; this repository uses `engine-m5n/build.sh` and `engine-m5n/serve/run_server.sh` as its entry points.

## What is in this fork / what is not

- `engine-m5n/` — the **3-card Mistral 5 Nano** engine (`m5n`), including:
  - 3-way split and padded slices for GDP attention, MQA/indexer, dense/shared/routed FFN, `latent_up`, output vocabulary, MTP head, vision and parking/snapshots.
  - OpenAI-compatible server, Strata web UI, telemetry, chat template, tokenizer and vision helpers.
  - MTP drafting, prompt-lookup windows, chunked prefill, pipelined chunk reading, conversation parking and state save/load.
- Other `engine-*` / `engine/` trees — inherited from upstream and **not yet ported to 3 cards**.
- **Not in git:** model weights (`*.gguf`, `mistral-5-nano/`), compiled binaries/logs (`engine-m5n/m5n`, `*.log`, etc.), and caches. The model set is ~57 GiB on disk: two NemoChonk shards (~53.4 GB), BF16 mmproj (~3.4 GB), and MTP head (~3.5 GB).

## Speed on our 3× P100 rig (125 W each, production build)

| Workload | Result |
|---|---|
| Reading 10,000 tokens (test program, chunks of 2,048) | **1,436 tok/s** FP16 · **924 tok/s** FP32 |
| Server prompt read (20,028 tokens) | **1,363 tok/s** FP16 |
| Writing new code (server, MTP drafts, 256-token replies) | **159–168 tok/s** warm · **107 tok/s** first cold 308-token reply · **148.9 tok/s** on a 464-token warm reply |
| Writing prose (server, 256 tokens) | **143 tok/s** warm |
| One token at a time, no drafts (server) | **131 tok/s** warm (two-card reference was ~104) |
| Model load | **26–34 s** |
| Long context (132,031-token prompt, `-c 135168`, K/V in RAM) | read at **1,393 tok/s** (94.8 s); state saved in 0.7 s, loaded in 0.5 s; next turn reused 131,072 tokens, read 972 in 1.75 s |
| Conversation park / return of 935 tokens | **8–9 ms** back, then 935 tokens reused |
| Vision (BF16 mmproj) | 988 rows in **3.7 s** warm / 8.6 s on the first picture including encoder load |

Short cold first replies are slower than steady-state because missing expert slices are copied from RAM over PCIe; steady-state decode is faster than the two-card 138 tok/s reference.

## How the 3-card engine splits Mistral 5 Nano

- **GDP:** 24 heads split 8 / 8 / 8.
- **MQA + indexer:** 16 query heads split 6 / 5 / 5 in 6 padded slots; K/V and indexer keys are whole on every card. The indexer splits positions/lists across all three cards and merges them in card order.
- **FFN / experts:** dense FFN 4,096 columns per card; shared expert and routed experts use 1,408 / 1,344 / 1,344 valid columns inside 1,536 padded columns (zero tails); `latent_up` uses 256 columns per card; output vocabulary is split 88,064 / 87,040 / 87,040 rows inside 88,064 padded rows. MTP uses the same splits.
- **Exchange:** every card has a per-source inbox for all ordered card pairs over P2P (mapped host-memory fallback); partial sums are reduced in fixed card order.
- **Padding cost:** the uniform padded shapes add ~12.5 % extra expert/attention arithmetic, accepted to keep the 256/512/1024 tiles aligned and the code reliable.
- **Vision:** the picture encoder runs on the three cards and exchanges K/V rows; F32, Q8_0 and BF16 mmproj files are supported (BF16 is widened to F32). A grid with fewer patch rows than cards falls back to the CPU encoder.
- **Parking/snapshots:** conversations and recurrent-state snapshots are copied to/from RAM across all three cards; `M5N_STATE_SAVE` / `M5N_STATE_LOAD` work with long contexts and K/V in RAM.
- **Not a bit-for-bit two-card build:** the 3-card layout uses padded slices and different reduction orders; output is within float error and our kernel sweeps gave the same top token / tiny KL across alternate paths.

## RAM budget (based on our measured usage)

Our live server process with the MTP head uses roughly **58–62 GiB of host RAM** on short contexts (our machine has 125 GiB):

| Item | RAM |
|---|---:|
| Pinned expert slices, 3 cards × 17.3 GiB (with MTP head) | **51.9 GiB** |
| Token table copy + runtime buffers/staging | ~5–8 GiB |
| Picture encoder from the first picture (BF16 mmproj) | ~3.4 GiB |
| Parked conversations (default `M5N_PARK_MIB`) | up to 8 GiB (keeps 6 GiB free) |
| K/V rows past 128k positions in page-locked RAM (8 KB/position) | 2.1 GiB at 256k · 4.3 GiB at 512k · 6.4 GiB at 768k · 8.6 GiB at 1M |

- **64 GiB free RAM** is the practical minimum for short contexts without pictures/parking.
- **72 GiB free** gives room for pictures and a few parked conversations.
- **96 GiB** is comfortable for normal 128k–256k use.
- **128 GiB** is recommended if running long contexts (512k–1M) with parking and pictures.
- Without the MTP head, expert slices drop to 16.7 GiB per card (~50.1 GiB total).
- **Build:** `engine-m5n/build.sh` refuses to start below **30 GiB free RAM** and stops if available falls below **20 GiB**; final build uses sm_60 with `sassfix`/`sassperm` active by default.
- **Engram tables:** Mistral 5 Nano has no Engram table. If/when we port models that do have Engram tables, keep the Engram data on **SSD** (mmap/streamed/tiered) instead of sizing RAM for it; the RAM numbers above assume no Engram in RAM. This fork has no Engram model ported yet.

Model storage is ~57 GiB (two NemoChonk shards + BF16 mmproj + MTP head); keep model files outside git under `mistral-5-nano/models/`.

## Build

```bash
export CUDA=/path/to/cuda-12.9   # CUDA 12.x with sm_60 support
export PATH="$CUDA/bin:$PATH"
export CXX=g++-13
bash engine-m5n/build.sh          # -> engine-m5n/m5n; log in engine-m5n/m5n.log
```

The output binary and logs are gitignored. Detailed switch documentation is in [`engine-m5n/README.md`](engine-m5n/README.md).

## Run the 3-card server

Models are expected in `mistral-5-nano/models/`:

```text
NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf
NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00002-of-00002.gguf
mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf          (or Q8_0 mmproj)
mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```

To download/verify them with the included helper:

```bash
python3 scripts/fetch_nemochonk.py mistral-5-nano/models
```

Example launch on our layout:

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

`m5n_tok` and `m5n_vis` (and the llama.cpp runtime libraries under `mistral-5-nano/`) are local helper binaries; their compile commands are in [`engine-m5n/README.md`](engine-m5n/README.md). `run_server.sh` enables FP16 chunk reads on sm_60 (`M5N_PF_HALF=auto`), MTP drafts, prompt lookup and the Strata web UI at `http://HOST:PORT/`; add `--no-webui` for API-only.

Useful server endpoints:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of Italy? Answer one word."}],"max_tokens":8,"temperature":0,"reasoning_effort":"low"}'
```

## Useful controls

| Variable | Default | Effect |
|---|---|---|
| `M5N_CHUNK` | 4096 (`run_server.sh`) | prompt chunk size; 0 = one token at a time |
| `M5N_PF_HALF` | auto (`1` on sm_60) | 1 = FP16 chunk reads, 0 = FP32 |
| `M5N_MTP` | 1 | set 0 to disable MTP head/drafts (saves ~0.6 GiB pinned RAM per card, ~1.8 GiB total) |
| `M5N_MTP_TOKENS` | `engine-m5n/serve/mtp_tokens.bin` | common-token subset for MTP drafts; 0 = full vocabulary |
| `M5N_LOOKUP` | 3 | prompt-lookup draft windows; 0 = off |
| `M5N_XCHG` | P2P | `host` forces mapped host-memory exchange |
| `M5N_KVRAM` | 1 | past 128k positions keep K/V rows in page-locked RAM |
| `M5N_PARK_MIB` | 8192 | conversation parking pool budget; 0 = off |
| `M5N_STATE_SAVE` / `M5N_STATE_LOAD` | off | save/load long-context state files |
| `M5N_GPU_INDICES` | `0,1,2` | telemetry GPU indices |

## Status / roadmap

- [x] 3-card engine-m5n for Mistral 5 Nano (all layers, MTP, vision, parking/snapshots, P2P exchange).
- [x] CUDA sm_60 build with sassfix/sassperm, 3-card server/web UI/telemetry.
- [ ] Port the other upstream engines (`q4e`, `hy41`, `ds4`, `mg`, `ink2`, `strata-split-2`, …) to 3 cards.
- [ ] 3-card Engram/SSD-tier support for future Engram models.

This repository is a fork of [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100); upstream two-card engines and history remain available there.
