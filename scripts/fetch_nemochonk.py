#!/usr/bin/env python3
"""Resumable multi-connection downloader for the pinned NemoChonk model files.

Usage: fetch_nemochonk.py [OUT_DIR]   (default: the mistral-5-nano data folder beside the repo)
AtomicChat's sharded NemoChonk MXFP4_MOE model and BF16 mmproj come from AtomicChat's repository; its MTP
head (absent from the AtomicChat upload) comes from ggml-org's official MXFP4 upload.
Every file is checked against the SHA-256 from the HF repository; when all are complete OUT_DIR/.verified is written.
Partial downloads stay as .part (+ .part.done) and resume. Safe to run again: complete files are only re-hashed.
"""
import concurrent.futures
import hashlib
import os
import sys
import threading
import time
import urllib.request

REV = "2d97c7fa3125be8cd9be881d815518bfcdbe8d71"
BASE = "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/" + REV + "/"
MTP_REV = "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b"
MTP_BASE = "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/" + MTP_REV + "/"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mistral-5-nano", "models")
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT)
FILES = [
    (BASE + urllib.request.quote("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf"),
     "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf", 31282506496,
     "441b004ff6e5328db1e96e561967085d06043338391ebaa0b91dd22cef79e1ac"),
    (BASE + urllib.request.quote("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00002-of-00002.gguf"),
     "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00002-of-00002.gguf", 22100037408,
     "57efcb8a617e011dea170b66481a59222ea9c9b9684889189ce4c96bfe5a2185"),
    (BASE + urllib.request.quote("mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"),
     "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", 3375478720,
     "89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd"),
    (MTP_BASE + urllib.request.quote("mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"),
     "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", 3530462432,
     "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19"),
]
CHUNK = 32 << 20
WORKERS = 12
lock = threading.Lock()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_range(url, start, end, part, retries=8):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status}")
                if r.status == 200 and start != 0:
                    raise RuntimeError("server ignored Range")
                pos = start
                fd = os.open(part, os.O_WRONLY)
                try:
                    while pos <= end:
                        b = r.read(min(1 << 20, end + 1 - pos))
                        if not b:
                            raise RuntimeError("short read")
                        os.pwrite(fd, b, pos)
                        pos += len(b)
                        with lock:
                            done[0] += len(b)
                finally:
                    os.close(fd)
            return
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(1 + attempt * 2)


done = [0]
total_expected = sum(f[2] for f in FILES)


def progress():
    last = time.time()
    last_done = 0
    while True:
        time.sleep(10)
        with lock:
            d = done[0]
        now = time.time()
        sp = (d - last_done) / (now - last) / 1e6
        last, last_done = now, d
        print(f"[{time.strftime('%H:%M:%S')}] total {d/1e9:.2f}/{total_expected/1e9:.2f} GB, {sp:.1f} MB/s", flush=True)


os.makedirs(OUT, exist_ok=True)
for url, name, size, digest in FILES:
    dst = os.path.join(OUT, name)
    part = dst + ".part"
    if os.path.exists(dst) and os.path.getsize(dst) == size and sha256(dst) == digest:
        with lock:
            done[0] += size
        print(f"already complete: {name}", flush=True)
        continue
    if os.path.exists(dst):
        print(f"existing {name} does not match; removing", flush=True)
        os.unlink(dst)
    if os.path.exists(part) and os.path.getsize(part) != size:
        os.truncate(part, 0)
    if not os.path.exists(part):
        with open(part, "wb") as f:
            f.truncate(size)
    print(f"downloading {name} ({size/1e9:.2f} GB)", flush=True)
    jobs = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    mark = part + ".done"
    done_set = set()
    if os.path.exists(mark):
        with open(mark) as f:
            done_set = {int(x) for x in f.read().split() if x}
    file_done = len(done_set) * CHUNK
    with lock:
        done[0] += min(file_done, size)
    todo = [j for i, j in enumerate(jobs) if i not in done_set]
    t0 = time.time()
    if todo:
        if not any(t.name == "progress" for t in threading.enumerate()):
            th = threading.Thread(target=progress, daemon=True, name="progress")
            th.start()
        with open(mark, "a") as mf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = {ex.submit(fetch_range, url, s, e, part): (i, s, e) for i, (s, e) in enumerate(jobs) if i not in done_set}
                for fut in concurrent.futures.as_completed(futs):
                    i, s, e = futs[fut]
                    fut.result()
                    mf.write(f"{i}\n")
                    mf.flush()
    print(f"verifying {name}", flush=True)
    h = hashlib.sha256()
    with open(part, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    if h.hexdigest() != digest:
        print(f"SHA256 MISMATCH for {name}: {h.hexdigest()} != {digest}", flush=True)
        sys.exit(1)
    os.replace(part, dst)
    if os.path.exists(mark):
        os.unlink(mark)
    print(f"done {name} in {time.time()-t0:.1f} s", flush=True)

with open(os.path.join(OUT, ".verified"), "w") as f:
    for url, name, size, digest in FILES:
        f.write(f"{digest}  {name}\n")
print("ALL DONE", flush=True)
