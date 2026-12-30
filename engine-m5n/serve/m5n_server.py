#!/usr/bin/env python3
"""m5n_server.py --port N [--host H] [--alias A] --model NANO.gguf [-c CTX] --engine m5n --tok m5n_tok   (19 Dec 2026)

An OpenAI-compatible HTTP server for Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on engine-m5n, also answering what a llama-server
client (our node and bridge) asks: /health (loaded: false while the engine loads), /props, /slots, /tokenize, /apply-template,
/metrics, /v1/models and /v1/chat/completions with and without "stream". It also serves the Strata browser web app (serve/web,
vendored from Strata v0.2.9, MIT) at / with the JSON /metrics, /v1/status, /api/requests, /settings, /config, /mcp, /load and
/unload endpoints it expects.

- The engine is `m5n --serve --native MODEL --max-context CTX`, q4e's line protocol on its stdin / stdout (q4e_serve.hpp): token
  ids only. It keeps one conversation and goes back to a snapshot of its recurrent states where a new prompt parts from it.
- The prompt is the GGUF's own Jinja chat template (Mistral's: [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS] with the
  reasoning effort low / high / max, [INST] ... [/INST], [THINK] ... [/THINK], [TOOL_CALLS]name[ARGS]{json}, [TOOL_RESULTS]),
  rendered as transformers does (sandboxed, trim_blocks, lstrip_blocks, tojson without ASCII escapes) with an empty bos_token:
  the tokenizer adds the BOS the vocabulary asks for.
- Tokens come from m5n_tok (llama.cpp's own tekken tokenizer, the vocabulary only, a process that stays up); text back from the
  GGUF's vocabulary (GPT-2 byte level).
- The reply: [THINK] ... [/THINK] streams as reasoning_content, the rest as content, each [TOOL_CALLS]name[ARGS]{json} as a
  tool call. EOS (</s>) ends it.
- Effort: reasoning_effort or chat_template_kwargs.reasoning_effort; none / minimal / low -> low, medium / high -> high,
  xhigh / max -> max; none given: M5N_EFFORT (high, the template's own default).
- Drafts: M5N_LOOKUP=3 has the engine verify prompt-lookup drafts (the conversation's own earlier tokens) in windows of up to 4.
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: M5N_TEMP (0.7) and M5N_TOP_P (0.95).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
- Pictures (--mmproj, 20 Dec): data: URLs; the engine encodes them on the cards (24 Dec; --vis-on cpu: m5n_vis on the CPU), cached
  by hash, and reads their rows by GENI
  (--vision). SIGTERM stops the engine, tokenizer and encoder too.
- Web app: `/` serves the Strata page (serve/web: Chat, Monitor, About; no CDN, no network beyond this server). `/metrics`
  answers JSON for the page, and Prometheus text when Accept says text/plain or openmetrics or `?format=prometheus` asks
  (also at `/metrics/prometheus`). `/health` carries loaded/model/max_context/...; `/settings` keeps the page's shared
  Chat defaults (optionally in --web-settings); `/mcp` is empty; `/load` waits for the engine; `/unload` answers unsupported
  (the engine keeps its weights); `/config` answers 404 (there is no run config). `--no-webui` serves the API only.
"""
import argparse
import base64
import codecs
import collections
import ctypes
import json
import os
import queue
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import hashlib
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


def ctx_arg(s):
    """-c: a count of positions, or 128k / 256k / 512k / 768k / 1m (k = 1024; all tested, 128k the default). A position takes memory from the
    expert slots only once the conversation reaches it (M5N_KVGROW); past 128k it is 2 KB a card and 8 KB of RAM (M5N_KVRAM)"""
    t = s.strip().lower()
    n = int(t[:-1]) * 1024 if t.endswith("k") else int(t[:-1]) * 1048576 if t.endswith("m") else int(t)
    if not 8192 <= n <= 1048576:
        raise argparse.ArgumentTypeError(f"-c {s}: from 8192 to 1048576 (1m, the model's own) positions")
    return n


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--alias", default="mistral5-nano")
ap.add_argument("--model", required=True)
ap.add_argument("-c", "--ctx", type=ctx_arg, default=131072, help="128k (default), 256k, 512k, 768k or 1m, or a count of positions")
ap.add_argument("--engine", required=True, help="engine-m5n's m5n")
ap.add_argument("--tok", required=True, help="m5n_tok (the tokenizer that stays up)")
ap.add_argument("--mmproj", default="", help="the model's vision projector (mmproj GGUF): pictures")
ap.add_argument("--vis-on", choices=["cards", "cpu"], default=os.environ.get("M5N_VIS_ON", "cards"),
                help="where pictures are encoded: by the engine on the cards, or by m5n_vis on the CPU (also the way out when the cards cannot)")
ap.add_argument("--vis", default="", help="m5n_vis (default: beside --tok)")
ap.add_argument("--vis-threads", type=int, default=int(os.environ.get("M5N_VIS_THREADS", "14")))
ap.add_argument("--vis-max-tokens", type=int, default=int(os.environ.get("M5N_VIS_MAX_TOKENS", "1024")),
                help="a picture's most encoder rows (a bigger one is scaled down: the CPU encode takes about 60 ms a row)")
ap.add_argument("--no-webui", action="store_true", help="serve the API only, without the Strata browser web app")
ap.add_argument("--web-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"),
                help="the Strata web app's files (default: serve/web beside this script)")
ap.add_argument("--web-settings", default="", help="JSON file where the web app's shared Chat settings are kept")
ap.add_argument("--chat-template-file", default=os.environ.get("M5N_CHAT_TEMPLATE_FILE", ""),
                help="a Jinja chat template file overriding the GGUF's tokenizer.chat_template (like llama.cpp's flag)")
A, _unknown = ap.parse_known_args()
WEB_ROOT = os.path.abspath(A.web_dir)

import gguf  # noqa: E402  (llama.cpp's gguf-py, in the venv that runs this)
import jinja2  # noqa: E402
import jinja2.sandbox  # noqa: E402
try:  # the Monitor tab's hardware readings (serve/telemetry.py, from Strata v0.2.9)
    from telemetry import Telemetry  # noqa: E402
except Exception:
    Telemetry = None

EOS, T_INST, T_INST_END, T_TOOL_CALLS, T_ARGS, T_CALL_ID, T_THINK, T_THINK_END = 2, 3, 4, 9, 32, 33, 34, 35
EFFORT = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max",
          "max": "max", "maximum": "max"}
EFFORT_DEFAULT = os.environ.get("M5N_EFFORT", "high")
TEMP_DEFAULT = float(os.environ.get("M5N_TEMP", "0.7"))
LOOKUP = int(os.environ.get("M5N_LOOKUP", "0"))   # drafts a window from the conversation itself (0: none; 3: a window of 4)
TOP_P_DEFAULT = float(os.environ.get("M5N_TOP_P", "0.95"))
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25
PAGE_CSP = "frame-src 'none'"
# The engine (src/q4e_serve.cpp) refuses a GEN unless prompt + max_new + 8 fit the context: the server keeps the same
# 8 positions free, so a shortened answer is never refused, and a prompt with no room left gets a 400 (#74).
ENGINE_SPARE = 8

r = gguf.GGUFReader(A.model)
f = r.fields["tokenizer.ggml.tokens"]
TOKS = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
tt = r.fields["tokenizer.ggml.token_type"]
TYPES = [int(tt.parts[i][0]) for i in tt.data]
tf = r.fields.get("tokenizer.chat_template")
TEMPLATE = bytes(tf.parts[tf.data[0]]).decode("utf-8") if tf is not None else ""
del r, f, tt, tf
if A.chat_template_file:
    # Some quantizers ship a stripped template (AtomicChat's MXFP4 builds have a 787-byte one without tools, pictures or
    # thinking): the official template from llama.cpp's models/templates/ restores those (README: --chat-template-file).
    with open(A.chat_template_file, encoding="utf-8") as _tf:
        TEMPLATE = _tf.read()
CONTROL = {i for i, t in enumerate(TYPES) if t == 3}
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(i):
    t = TOKS[i]
    return t.encode() if i in CONTROL else bytes(BYTEDEC.get(ch, ord("?")) for ch in t)


# ------------------------------------------------------------------ the template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = _tojson
_env.globals["raise_exception"] = _raise
TMPL = _env.from_string(TEMPLATE)


def _part_text(p):
    if not isinstance(p, dict):
        return {"type": "text", "text": str(p)}
    ty = p.get("type")
    if ty in ("text", "input_text", "output_text"):
        return {"type": "text", "text": p.get("text") or ""}
    if ty == "media_marker":
        return {"type": "media_marker", "text": p.get("text") or ""}
    if ty in ("image_url", "image", "input_image"):
        return {"type": "text", "text": "[image: this server was started without --mmproj]"}
    if ty == "thinking":
        return {"type": "thinking", "thinking": p.get("thinking") or ""}
    return {"type": "text", "text": p.get("text") or json.dumps(p, ensure_ascii=False)}


def clean_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        m = dict(m)
        role = m.get("role") or "user"
        if role == "developer":
            role = "system"
        m["role"] = role
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [_part_text(p) for p in c]
            if role != "assistant":   # thinking parts only in the assistant's messages; keep media markers
                m["content"] = [p if p["type"] in ("text", "media_marker") else {"type": "text", "text": p.get("thinking", "")} for p in m["content"]]
        elif c is not None and not isinstance(c, str):
            m["content"] = json.dumps(c, ensure_ascii=False)
        if role == "assistant":
            calls = []
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = (tc or {}).get("function") or {}
                calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": fn.get("name") or "", "arguments": fn.get("arguments") or {}}})
            if calls:
                m["tool_calls"] = calls
        out.append(m)
    return out


def effort_of(body):
    v = body.get("reasoning_effort")
    if v is None:
        v = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")


def render(messages, tools, effort, bos=""):
    tl = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type", "function") == "function":
            fn = t.get("function", t)
            tl.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                         "parameters": fn.get("parameters") or {}}})
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       eos_token="</s>", add_generation_prompt=True)


# ------------------------------------------------------------------ the tokenizer (m5n_tok, kept up)
def _pdeath():
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG: this server gone, the child goes
    except Exception:
        pass


class Tok:
    def __init__(self):
        self.lock = threading.Lock()
        self.p = None

    def ids(self, text, bos):
        s = self.csv(text, bos)[1]
        return [int(x) for x in s.split(b",")] if s else []

    def csv(self, text, bos):
        """The text's token ids as the engine's GEN line takes them: (how many, b"ID,ID,..."). 27 Dec: m5n_tok keeps the ids of the pieces it has
        seen, and nothing here goes over them one by one (a 25k prompt of a running conversation: 150-300 ms -> a few)."""
        b = text.encode("utf-8")
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                # no PR_SET_PDEATHSIG here: it fires when the THREAD that started the child ends (a request's), and the next
                # request found the tokenizer killed under it (19 Dec). m5n_tok ends by itself when its stdin closes.
                self.p = subprocess.Popen([A.tok, "--model", A.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                ready = self.p.stdout.readline()
                if not ready.startswith(b"ready"):
                    raise RuntimeError("m5n_tok did not start")
            self.p.stdin.write(f"{len(b)} {1 if bos else 0} t\n".encode() + b)
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
            if ans and ans[0] == b"okt":
                n, k = int(ans[1]), int(ans[2])
                out = self.p.stdout.read(k + 1)[:k]
                if len(out) != k:
                    raise RuntimeError("m5n_tok: a short answer")
                return n, out
        if not ans or ans[0] != b"ok":
            raise RuntimeError("m5n_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
        return len(ans) - 1, b",".join(ans[1:])   # (an m5n_tok built before 27 Dec)


TOK = Tok()


# ------------------------------------------------------------------ pictures (--mmproj; 20 Dec): m5n_vis kept up, the engine's GENI
IMG_PAD = 10                      # [IMG]: the engine's image_pad; a picture is a run of them (the engine gives them their rows)
IMG_RE = re.compile("(\\d+)")   # a picture's place in the rendered prompt (private-use characters around its index)


def _img_source(p):
    v = p.get("image_url", p.get("image", p.get("url")))
    if isinstance(v, dict):
        v = v.get("url", v.get("data"))
    if not isinstance(v, str) or not v:
        raise ValueError("an image part without a url")
    if v.startswith("data:"):
        head, _, b64 = v.partition(",")
        if ";base64" not in head:
            raise ValueError("an image data: URL that is not base64")
        return base64.b64decode(b64)
    raise ValueError("images are taken as data: URLs only")


def take_images(messages):
    """The messages with each picture replaced by a text marker (its index), and the pictures' bytes in that order."""
    pics, out = [], []
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
                    pics.append(_img_source(p))
                    parts.append({"type": "media_marker", "text": f"{len(pics) - 1}"})
                else:
                    parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out, pics


class Pic:
    def __init__(self, sha):
        self.sha = sha
        self.n, self.post = 0, []   # its rows, the token ids that follow it
        self.pix = self.rows = None   # files: the prepared pixels (--vis-on cards), the encoder's rows


class Vis:
    """Pictures become rows (the SVE1 records GENI reads), kept by the hash of the picture's bytes: a conversation's next turn sends the
    same picture again without a second encode. m5n_vis, kept up, prepares the pixels and the engine encodes them (its VIS command, under
    LOCK); with --vis-on cpu, or when the engine refuses, m5n_vis (another process, mtmd on the CPU) makes the rows."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cards = A.vis_on == "cards"
        self.p = {}   # "pixels" / "rows" -> m5n_vis in that mode
        base = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        for d in os.listdir(base):   # what a server that was killed left there
            m = re.fullmatch(r"m5n-vis-pid(\d+)-\w+", d)
            if m and not os.path.exists("/proc/" + m[1]):
                shutil.rmtree(os.path.join(base, d), ignore_errors=True)
        self.dir = tempfile.mkdtemp(prefix=f"m5n-vis-pid{os.getpid()}-", dir=base)
        self.cache = {}   # sha -> Pic; insertion order = age
        self.exe = A.vis or os.path.join(os.path.dirname(os.path.abspath(A.tok)), "m5n_vis")

    def _ask(self, mode, data, sha):   # the file it wrote and the numbers of its answer: rows, ms, the ids after the picture
        p = self.p.get(mode)
        if p is None or p.poll() is not None:
            cmd = [self.exe, "--model", A.model, "--mmproj", A.mmproj, "--threads", str(A.vis_threads), "--max-tokens", str(A.vis_max_tokens)]
            p = self.p[mode] = subprocess.Popen(cmd + (["--pixels"] if mode == "pixels" else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))   # (it ends with its stdin; a death signal would come with this thread)
            first = p.stdout.readline().split()
            if first != ([b"ready", b"pixels"] if mode == "pixels" else [b"ready"]):
                p.kill()
                raise RuntimeError("m5n_vis did not start" + (" (an older build without --pixels?)" if first == [b"ready"] else ""))
        pic, out = os.path.join(self.dir, sha + ".img"), os.path.join(self.dir, sha + (".pix" if mode == "pixels" else ".sve"))
        with open(pic, "wb") as f:
            f.write(data)
        try:
            p.stdin.write(f"{out}\t{pic}\n".encode())
            p.stdin.flush()
            ans = p.stdout.readline().decode("utf-8", "replace").split()
        finally:
            os.unlink(pic)
        if not ans or ans[0] != "ok":
            raise RuntimeError("m5n_vis: " + (" ".join(ans[1:12]) or "it ended"))
        return out, [int(x) for x in ans[1:]]

    def prepare(self, data):
        """What the prompt needs of a picture: how many rows it has and the ids after it (with --vis-on cpu its rows too)."""
        sha = hashlib.sha256(data).hexdigest()
        with self.lock:
            if sha in self.cache:
                pic = self.cache[sha] = self.cache.pop(sha)
                return pic
            pic = Pic(sha)
            if self.cards:
                try:
                    pic.pix, v = self._ask("pixels", data, sha)
                except (RuntimeError, OSError) as ex:
                    if "cannot read the picture" in str(ex):
                        raise ValueError(str(ex))
                    print(f"m5n_server: {ex}; the picture on the CPU", file=sys.stderr, flush=True)
            if pic.pix is None:
                pic.rows, v = self._ask("rows", data, sha)
                print(f"m5n_server: a picture, {v[0]} rows in {v[1]} ms on the CPU", file=sys.stderr, flush=True)
            pic.n, pic.post = v[0], v[2:]
            self.cache[sha] = pic
            return pic

    def rows(self, data):
        """A picture's rows file; the caller holds LOCK (the engine is free)."""
        pic = self.prepare(data)
        if pic.rows:
            return pic.rows
        out = os.path.join(self.dir, pic.sha + ".sve")
        ENGINE.send(f"VIS {pic.pix}\t{out}")
        ans = None
        while ans is None:
            ans = ENGINE.line(1.0)
        if ans.startswith("VIS "):
            pic.rows = out
            print(f"m5n_server: a picture, {pic.n} rows in {ans.split()[2]} ms on the cards", file=sys.stderr, flush=True)
        else:
            print(f"m5n_server: {ans}; the picture on the CPU", file=sys.stderr, flush=True)
            with self.lock:
                pic.rows, v = self._ask("rows", data, pic.sha)
            if v[0] != pic.n:
                pic.rows = None
                raise RuntimeError(f"m5n_vis: {v[0]} rows where the prompt has {pic.n}")
            print(f"m5n_server: a picture, {v[0]} rows in {v[1]} ms on the CPU", file=sys.stderr, flush=True)
        os.unlink(pic.pix)
        pic.pix = None
        return pic.rows

    def trim(self):   # the 32 used last stay (LOCK held: no request is about to read a file)
        with self.lock:
            while len(self.cache) > 32:
                pic = self.cache.pop(next(iter(self.cache)))
                for f in (pic.pix, pic.rows):
                    try:
                        if f:
                            os.unlink(f)
                    except OSError:
                        pass

    def embeddings(self, datas, alive):
        """The file for GENI: the pictures' records in prompt order. Under LOCK."""
        emb = tempfile.NamedTemporaryFile(prefix="geni-", suffix=".sve", dir=self.dir, delete=False)
        try:
            with emb:
                for d in datas:
                    alive()
                    with open(self.rows(d), "rb") as g:
                        emb.write(g.read())
        except BaseException:
            os.unlink(emb.name)
            raise
        self.trim()
        return emb.name


VIS = None


def prompt_ids(text, pics):
    """The rendered prompt's token ids (how many, b"ID,ID,..."); with pictures also their bytes in prompt order and their keys (img_keys: a hash
    of each picture's bytes, so a later turn's prefix matches without its rows)."""
    if not pics:
        return TOK.csv(text, True), None, None
    if VIS is None:
        raise ValueError("this server was started without --mmproj: no pictures")
    pieces = IMG_RE.split(text)
    n, ids, datas, keys = 0, [], [], []
    for j, piece in enumerate(pieces):
        if j % 2 == 0:
            if piece or j == 0:
                k, s = TOK.csv(piece, j == 0)
                if k:
                    n += k
                    ids.append(s)
        else:
            pic = VIS.prepare(pics[int(piece)])
            cells = [IMG_PAD] * pic.n + pic.post
            n += len(cells)
            ids.append(",".join(map(str, cells)).encode())
            datas.append(pics[int(piece)])
            keys.append(pic.sha[:16])
    return (n, b",".join(ids)), datas, keys

# ------------------------------------------------------------------ the engine (q4e's line protocol)
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "t_start": 0.0,
         "info": "", "max_tokens": 0, "first_token": 0.0, "phase": None, "prefill_tok_s_mean": None, "queued": 0}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0}
LOCK = threading.Lock()
STATUS_LOCK = threading.RLock()
RATE = collections.deque(maxlen=32)          # (time, generated) samples for the web app's live tok/s window
STARTED_AT = time.time()
WEB_TOTALS = {"since": STARTED_AT, "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
              "prompt_ms": 0.0, "decode_ms": 0.0}
WEB_HISTORY = collections.deque(maxlen=500)  # one summary record per finished request (the Monitor tab's table)
API_REQUESTS = collections.deque(maxlen=100)  # last 100 records for /api/requests and /api-monitor
LAST_TIMINGS = None
SHARED = {}                                  # the web app's Chat settings for every client (/settings)
SHARED_LOCK = threading.Lock()
TELEMETRY = None                             # telemetry.Telemetry, started in __main__


class Engine:
    def __init__(self):
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx)] + (["--vision"] if A.mmproj else [])
        if LOOKUP > 0:   # 21 Dec: prompt-lookup drafts verified in windows of up to 4 tokens (the same tokens, faster on repeats)
            cmd += ["--lookup", str(LOOKUP)]
        print("m5n_server: starting " + " ".join(cmd), file=sys.stderr, flush=True)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=_pdeath,
                                  env=dict(os.environ, M5N_MMPROJ=A.mmproj) if A.mmproj else None)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                STATE["ready"] = True
                print(f"m5n_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = self.p.wait()
        print(f"m5n_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
        os._exit(1)

    def send(self, s):
        self.p.stdin.write((s if isinstance(s, bytes) else s.encode()) + b"\n")
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


ENGINE = None


def gen_line(ids, mx, body, emb=None, keys=None):
    kv = [f"img_keys={','.join(keys)}"] if emb else []

    def num(key, name, conv=float):
        v = body.get(key)
        if v is not None:
            try:
                kv.append(f"{name}={conv(v)}")
            except (TypeError, ValueError):
                pass

    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")
    num("temperature", "temperature")
    num("top_p", "top_p")
    num("top_k", "top_k", int)
    num("min_p", "min_p")
    num("repeat_penalty", "penalty_repeat")
    num("frequency_penalty", "penalty_freq")
    num("presence_penalty", "penalty_present")
    num("repeat_last_n", "penalty_last_n", int)
    num("seed", "seed", int)
    return " ".join(["GENI" if emb else "GEN", str(mx)] + kv + ([emb] if emb else [])).encode() + b" " + ids


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
class Parts:
    def __init__(self):
        self.mode = "c"          # c content, r reasoning, name / id / args inside a [TOOL_CALLS]
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.name, self.args = [], []
        self.calls = 0
        self.content_started = False

    def _flush(self, out):
        t = self.dec.decode(b"", final=True)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        if t:
            self._text(t, out)

    def _text(self, t, out):
        if self.mode == "r":
            out.append(("r", t))
        elif self.mode == "c":
            if not self.content_started:   # the answer's first characters after [/THINK]: no leading blank lines
                t = t.lstrip("\n")
                if not t:
                    return
                self.content_started = True
            out.append(("c", t))
        elif self.mode == "name":
            self.name.append(t)
        elif self.mode == "args":
            self.args.append(t)

    def _end_call(self, out):
        if self.mode in ("name", "args", "id"):
            name = "".join(self.name).strip()
            raw = "".join(self.args).strip()
            try:
                args = json.dumps(json.loads(raw), ensure_ascii=False) if raw else "{}"
            except ValueError:
                args = raw
            if name:
                out.append(("tool", {"name": name, "arguments": args}))
                self.calls += 1
            self.name, self.args = [], []
            self.mode = "c"

    def feed(self, tok):
        out = []
        if tok in CONTROL:
            self._flush(out)
            if tok == T_THINK:
                self._end_call(out)
                self.mode = "r"
            elif tok == T_THINK_END:
                self.mode = "c"
            elif tok == T_TOOL_CALLS:
                self._end_call(out)
                self.mode = "name"
            elif tok == T_CALL_ID:
                if self.mode == "name":
                    self.mode = "id"
            elif tok == T_ARGS:
                if self.mode in ("name", "id"):
                    self.mode = "args"
            elif tok == EOS:
                self._end_call(out)
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._flush(out)
        self._end_call(out)
        return out


# ------------------------------------------------------------------ the Strata web app's settings and endpoints
def clean_shared_defaults(d):
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":
            if value not in ("none", "low", "medium", "high"):
                raise ValueError("reasoning_effort: none, low, medium or high")
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise ValueError("top_k: an integer 1..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "reasoning_budget_tokens":
            if not number or value != int(value) or value < 0:
                raise ValueError("reasoning_budget_tokens: a whole number of tokens (0: no budget)")
            value = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p") else value
    return out


def apply_shared(body):
    """The request with the web app's shared defaults filled in where it names none."""
    with SHARED_LOCK:
        shared = dict(SHARED)
    if not shared:
        return body
    b = dict(body)
    if shared.get("max_tokens") and not b.get("max_tokens") and not b.get("max_completion_tokens"):
        b["max_tokens"] = shared["max_tokens"]
    if shared.get("reasoning_effort"):
        ctk = b.get("chat_template_kwargs") if isinstance(b.get("chat_template_kwargs"), dict) else {}
        if b.get("reasoning_effort") in (None, "") and not b.get("reasoning") and \
                "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
            b["reasoning_effort"] = shared["reasoning_effort"]
    for k in ("temperature", "top_p", "top_k", "seed"):
        if b.get(k) is None and shared.get(k) is not None:
            b[k] = shared[k]
    return b


def load_shared():
    global SHARED
    if not A.web_settings:
        return
    try:
        with open(A.web_settings, encoding="utf-8") as f:
            data = json.load(f)
        SHARED = clean_shared_defaults(data)
        if SHARED:
            print(f"m5n_server: shared Chat settings from {A.web_settings}: {SHARED}", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        SHARED = {}


def save_shared():
    if not A.web_settings:
        return
    try:
        d = os.path.dirname(os.path.abspath(A.web_settings))
        os.makedirs(d, exist_ok=True)
        tmp = A.web_settings + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(SHARED), f, ensure_ascii=False, indent=2)
        os.replace(tmp, A.web_settings)
    except OSError as e:
        print(f"m5n_server: could not save shared settings: {e}", file=sys.stderr, flush=True)


def _rate_of(s, rate):
    if not s.get("busy") or not s.get("first_token"):
        return 0.0
    now = time.time()
    newest = rate[-1] if rate else None
    oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
    if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
        return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
    return s.get("n_decoded", 0) / max(RATE_MIN_SPAN_S, now - s["first_token"])


def _tok_s():
    with STATUS_LOCK:
        return _rate_of(dict(STATE), list(RATE))


def _tok_s_mean():
    with STATUS_LOCK:
        s = dict(STATE)
    if s.get("busy") and s.get("first_token"):
        return s.get("n_decoded", 0) / max(1e-6, time.time() - s["first_token"])
    return 0.0


def _prefill_tok_s_mean():
    with STATUS_LOCK:
        s = dict(STATE)
    if s.get("busy") and not s.get("first_token"):
        return s.get("prefill_tok_s_mean") or 0.0
    return 0.0


def telemetry_snapshot():
    if TELEMETRY is None:
        return {"now": {}, "history": {}, "static": {}}
    try:
        return TELEMETRY.snapshot()
    except Exception:
        return {"now": {}, "history": {}, "static": {}}


def record_request(rec):
    """Keep one finished request for the Monitor tab, /api/requests and the server's totals."""
    with STATUS_LOCK:
        WEB_HISTORY.append(rec)
        API_REQUESTS.append(rec)
        t = WEB_TOTALS
        t["requests"] += 1
        t["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
        t["reused"] += int(rec.get("reused") or 0)
        t["output_tokens"] += int(rec.get("output_tokens") or 0)
        t["prompt_ms"] += float(rec.get("prompt_ms") or 0)
        t["decode_ms"] += float(rec.get("decode_ms") or 0)


def api_request_detail(request_id):
    with STATUS_LOCK:
        for rec in reversed(API_REQUESTS):
            if rec.get("id") == request_id:
                return dict(rec)
    return None


def api_requests_list():
    with STATUS_LOCK:
        return [dict(r) for r in reversed(API_REQUESTS)]


def metrics_snapshot(all_requests=False):
    """GET /metrics: the JSON the Strata web app's Monitor tab reads."""
    with STATUS_LOCK:
        s = dict(STATE)
        hist = list(WEB_HISTORY)
        totals = dict(WEB_TOTALS)
    now = time.time()
    busy = bool(s.get("busy"))
    if busy and not s.get("first_token"):
        state = "reading"
    elif busy:
        state = "generating"
    elif not s.get("ready"):
        state = "unloaded"
    else:
        state = "idle"
    total_new = max(0, int(s.get("n_total") or 0) - int(s.get("n_cache") or 0))
    live = {"state": state, "queued": int(s.get("queued") or 0), "phase": s.get("phase") if busy else None,
            "prompt_tokens": s.get("n_total") if busy else None,
            "prompt_read": s.get("n_done") if state == "reading" else None,
            "prompt_total": total_new if state == "reading" else None,
            "generated": s.get("n_decoded") if busy else None,
            "max_tokens": s.get("max_tokens") if busy else None,
            "elapsed_s": round(now - s["t_start"], 1) if busy and s.get("t_start") else None,
            "tok_s": round(_tok_s(), 1) if state == "generating" else None,
            "tok_s_mean": round(_tok_s_mean(), 1) if state == "generating" else None,
            "prefill_tok_s_mean": (round(s["prefill_tok_s_mean"], 1)
                                   if s.get("prefill_tok_s_mean") is not None else None) if busy else None,
            "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
    engine = {"model": A.alias, "max_context": A.ctx, "images": bool(A.mmproj), "kv": "fp16", "kv_resident": None, "cvec": 0}
    last = hist[-1] if hist else None
    conv = {"enabled": False, "budget_mib": None, "slots": None, "parked": 0, "bytes": 0, "evictions": 0,
            "parks": 0, "restores": 0, "last_event": None, "last_tokens": None, "last_at": None,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None, "last_prompt": last.get("prompt_tokens") if last else None}
    tel = telemetry_snapshot()
    return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
            "conversation_cache": conv, "requests_kept": len(hist), "totals": totals,
            "hardware": tel.get("now") or {}, "hardware_static": tel.get("static") or {},
            "history": tel.get("history") or {}, "time": now}


def v1_status():
    """GET /v1/status: what this server is and does, in the shape the Strata API Monitor page reads."""
    with STATUS_LOCK:
        s = dict(STATE)
        totals = dict(WEB_TOTALS)
        last_t = dict(LAST_TIMINGS) if LAST_TIMINGS else None
        last_at = WEB_HISTORY[-1].get("time") if WEB_HISTORY else None
    tel = telemetry_snapshot()
    hw, static = tel.get("now") or {}, tel.get("static") or {}

    def scaled(v, unit, digits=0):
        return round(v / unit, digits) if isinstance(v, (int, float)) else None

    running = int(bool(s.get("busy")))
    now = time.time()
    return {
        "service": "strata", "model": A.alias, "loaded": bool(s.get("ready")), "auto_load": False,
        "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                              "constrained_decoding": False, "stream_buffered": True},
        "engine": "m5n",
        "started": int(STARTED_AT), "uptime_s": int(now - STARTED_AT),
        "cache_max_tokens": A.ctx, "context": {"native": A.ctx, "max_positions": A.ctx},
        "concurrency": {"serving": 1, "requested": 1},
        "dialects": ["/v1/chat/completions"],
        "vision": {"enabled": bool(A.mmproj), "available": bool(A.mmproj), "error": None},
        "image_generation": {"enabled": False},
        "activity": {"requests": int(totals.get("requests") or 0) + running,
                     "in_flight": running + int(s.get("queued") or 0),
                     "last_request_at": int(last_at) if last_at else None},
        "last_timings": last_t, "vram": {},
        "machine": {
            "at": int(now),
            "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                    "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                    "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
            "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                    "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}


def prometheus_text():
    with STATUS_LOCK:
        busy = bool(STATE["busy"])
        t = dict(TOTALS)
    m = [("requests_processing", "gauge", 1 if busy else 0),
         ("prompt_tokens_total", "counter", t["prompt_tokens"]),
         ("prompt_seconds_total", "counter", round(t["prompt_seconds"], 6)),
         ("prompt_tokens_cached_total", "counter", t["cached_tokens"]),
         ("tokens_predicted_total", "counter", t["predicted"]),
         ("tokens_predicted_seconds_total", "counter", round(t["predicted_seconds"], 6))]
    return "".join(f"# TYPE llamacpp:{k} {ty}\nllamacpp:{k} {v}\n" for k, ty, v in m)


def wants_prometheus(accept, query):
    return ("format=prometheus" in (query or "") or "openmetrics" in (accept or "").lower()
            or "text/plain" in (accept or "").lower())


WEB_FLAT_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                  ".svg": "image/svg+xml"}
WEB_VENDOR_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                    ".woff2": "font/woff2"}
WEB_LOCALE_RE = re.compile(r"^[a-z]{2,3}(?:-[A-Z]{2})?\.json$")


def web_asset(path):
    """(file, content type, Cache-Control) for /web/* and /fonts/*, or None; only the whitelisted names and types."""
    if path.startswith("/fonts/"):
        name = path[len("/fonts/"):]
        if "/" in name or "\\" in name or not name.endswith(".woff2") or ".." in name:
            return None
        f = os.path.join(WEB_ROOT, "fonts", name)
        return (f, "font/woff2", "max-age=86400") if os.path.isfile(f) else None
    if path.startswith("/web/locales/"):
        name = path[len("/web/locales/"):]
        if not WEB_LOCALE_RE.match(name):
            return None
        f = os.path.join(WEB_ROOT, "locales", name)
        return (f, "application/json; charset=utf-8", "no-cache") if os.path.isfile(f) else None
    if path.startswith("/web/vendor/katex/"):
        if any(c in path for c in ("\\", ":", "%", "\0")) or ".." in path:
            return None
        root = os.path.realpath(os.path.join(WEB_ROOT, "vendor", "katex"))
        f = os.path.realpath(os.path.join(root, path[len("/web/vendor/katex/"):]))
        ctype = WEB_VENDOR_TYPES.get(os.path.splitext(f)[1])
        if ctype and (f == root or f.startswith(root + os.sep)) and os.path.isfile(f):
            return (f, ctype, "no-cache")
        return None
    if path.startswith("/web/"):
        name = path[len("/web/"):]
        ext = os.path.splitext(name)[1]
        if "/" in name or "\\" in name or ".." in name or ext not in WEB_FLAT_TYPES:
            return None
        f = os.path.join(WEB_ROOT, name)
        return (f, WEB_FLAT_TYPES[ext], "no-cache") if os.path.isfile(f) else None
    return None


# ------------------------------------------------------------------ HTTP
class ClientDisconnected(Exception):
    pass


class ChatStream:
    def __init__(self, handler, cid, created):
        self.h = handler
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}
        self.last = time.monotonic()
        self.calls = 0

    def start(self):
        h = self.h
        h.close_connection = True
        h.connection.settimeout(10)
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.event({"role": "assistant", "content": None})

    def write(self, data):
        try:
            self.h.wfile.write(data)
            self.h.wfile.flush()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.last = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            self.event({"reasoning_content" if kind == "r" else "content": val})
            return
        self.event({"tool_calls": [{"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                    "function": {"name": val["name"], "arguments": val["arguments"]}}]})
        self.calls += 1


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except ConnectionError:
            self.close_connection = True

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _gone(self, streaming):
        poller = select.poll()
        poller.register(self.connection, 0 if streaming else select.POLLIN)
        for _, events in poller.poll(0):
            if events & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                return True
            if events & select.POLLIN:
                try:
                    return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True
        return False

    def _send_file(self, fname, ctype, cache="no-cache", extra_headers=None):
        try:
            with open(fname, "rb") as f:
                b = f.read()
        except OSError:
            return self._send(404, {"error": {"message": "not found"}})
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except ConnectionError:
            self.close_connection = True

    def _send_page(self, name, csp=None):
        extra = {"Content-Security-Policy": csp} if csp else None
        return self._send_file(os.path.join(WEB_ROOT, name), "text/html; charset=utf-8", "no-cache", extra)

    def _own_page(self, what):
        """JSON and no foreign Origin, as Strata's server requires for /settings, /config, /load and /unload."""
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self._send(415, {"error": {"message": "send application/json"}})
            return False
        origin = (self.headers.get("Origin") or "").rstrip("/")
        if origin and origin.split("://", 1)[-1] != self.headers.get("Host", ""):
            self._send(403, {"error": {"message": f"{what} only from this server's own page"}})
            return False
        return True

    def do_GET(self):
        parts = urlsplit(self.path)
        path = parts.path
        query = parse_qs(parts.query)
        if not A.no_webui:
            if path in ("/", ""):
                return self._send_page("index.html", PAGE_CSP)
            if path == "/api-monitor":
                return self._send_page("monitor.html")
            if path.startswith("/web/") or path.startswith("/fonts/"):
                asset = web_asset(path)
                if asset is None:
                    return self._send(404, {"error": {"message": "not found"}})
                return self._send_file(*asset)
        if path in ("/health", "/api/health"):
            loaded = bool(STATE["ready"])
            body = {"status": "ok" if loaded else "loading", "max_context": A.ctx, "model": A.alias,
                    "images": bool(A.mmproj), "api_key": False, "image_generation": False, "loaded": loaded, "service": "strata"}
            if not loaded:
                body["error"] = {"message": "Loading model", "code": 503}
                return self._send(503, body)
            return self._send(200, body)
        if path == "/props":
            with SHARED_LOCK:
                shared = dict(SHARED)
            params = {"temperature": TEMP_DEFAULT, "top_p": TOP_P_DEFAULT, "top_k": 64,
                      "n_predict": shared.get("max_tokens", -1)}
            params.update({k: v for k, v in shared.items()
                           if k in ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty",
                                    "frequency_penalty", "repeat_penalty", "repeat_last_n")})
            return self._send(200, {"default_generation_settings": {"n_ctx": A.ctx, "params": params},
                                    "total_slots": 1, "model_path": A.model, "model_alias": A.alias,
                                    "chat_template": TEMPLATE, "build_info": "m5n",
                                    "modalities": {"vision": bool(A.mmproj), "audio": False},
                                    "is_sleeping": not STATE["ready"]})
        if path == "/slots":
            with STATUS_LOCK:
                st = dict(STATE)
            reading = st["busy"] and not st["n_decoded"]
            return self._send(200, [{"id": 0, "id_task": st["requests"], "n_ctx": A.ctx, "is_processing": st["busy"],
                                     "n_prompt_tokens": st["n_cache"] + st["n_done"] if reading else st["n_total"],
                                     "n_prompt_tokens_processed": st["n_done"], "n_prompt_tokens_cache": st["n_cache"],
                                     "n_prompt_tokens_total": st["n_total"],
                                     "next_token": [{"n_decoded": st["n_decoded"], "has_next_token": st["busy"]}]}])
        if path == "/metrics/prometheus" or (path == "/metrics" and
                                             wants_prometheus(self.headers.get("Accept", ""), parts.query)):
            return self._send(200, prometheus_text(), "text/plain; version=0.0.4; charset=utf-8")
        if path == "/metrics":
            return self._send(200, metrics_snapshot(all_requests=query.get("requests") == ["all"]))
        if path == "/v1/status":
            return self._send(200, v1_status())
        if path == "/api/requests":
            rid = (query.get("id") or [None])[0]
            if rid:
                rec = api_request_detail(rid)
                if rec is None:
                    return self._send(404, {"error": {"message": "request no longer retained"}})
                return self._send(200, rec)
            return self._send(200, {"requests": api_requests_list(), "retention": 100, "persistent": False,
                                    "loaded": bool(STATE["ready"]), "auto_load": False})
        if path == "/settings":
            with SHARED_LOCK:
                shared = dict(SHARED)
            return self._send(200, {"shared": bool(shared), "defaults": shared})
        if path == "/config":
            return self._send(404, {"error": {"message": "this server was started without a run config"}})
        if path == "/mcp":
            return self._send(200, {"servers": [], "tools": 0})
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "m5n",
                                                                "meta": {"n_ctx_train": 1048576, "n_ctx": A.ctx}}]})
        return self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        parts = urlsplit(self.path)
        path = parts.path
        try:
            body = self._body()
        except Exception as ex:
            return self._send(400, {"error": f"bad json: {ex}"})
        try:
            if path == "/tokenize":
                return self._send(200, {"tokens": TOK.ids(body.get("content") or "", bool(body.get("add_special")))})
            if path == "/apply-template":
                return self._send(200, {"prompt": render(body.get("messages") or [], body.get("tools"), effort_of(body), "<s>")})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        if path == "/settings":
            if not self._own_page("settings can be changed"):
                return
            try:
                if not isinstance(body, dict) or "defaults" not in body:
                    raise ValueError('the body must be {"defaults": {...}} to set them, or {"defaults": null} to clear them')
                shared = clean_shared_defaults(body["defaults"])
            except ValueError as ex:
                return self._send(400, {"error": {"type": "invalid_request_error", "message": str(ex)}})
            with SHARED_LOCK:
                SHARED.clear()
                SHARED.update(shared)
            save_shared()
            print("m5n_server: other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "m5n_server: other apps use their own settings again", file=sys.stderr, flush=True)
            return self._send(200, {"shared": bool(shared), "defaults": shared})
        if path == "/config":
            if not self._own_page("the run config can be changed"):
                return
            return self._send(404, {"error": {"message": "this server was started without a run config"}})
        if path == "/load":
            if not self._own_page("the model can be loaded or unloaded"):
                return
            end = time.monotonic() + 180.0
            while not STATE["ready"] and time.monotonic() < end:
                time.sleep(0.25)
            if STATE["ready"]:
                return self._send(200, {"status": "loaded"})
            return self._send(503, {"error": {"type": "server_error", "message": "the engine is still loading"}})
        if path == "/unload":
            if not self._own_page("the model can be loaded or unloaded"):
                return
            return self._send(200, {"status": "unsupported"})
        if path in ("/v1/images/generations", "/images/generations"):
            return self._send(501, {"error": {"message": "image generation is not supported by this server"}})
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(body)
        return self._send(404, {"error": {"message": "not found"}})

    def chat(self, body):
        global LAST_TIMINGS
        t0 = time.time()
        if not STATE["ready"]:
            return self._send(503, {"error": {"message": "Loading model", "code": 503}})
        if not isinstance(body, dict):
            return self._send(400, {"error": {"message": "the request body must be a JSON object"}})
        body = apply_shared(body)
        try:
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            msgs, pics = take_images(body.get("messages") or [])
            (n_ids, ids), used, keys = prompt_ids(render(msgs, tools, effort_of(body)), pics)
        except jinja2.exceptions.TemplateError as ex:
            return self._send(400, {"error": {"message": f"chat template: {ex}"}})
        except ValueError as ex:
            return self._send(400, {"error": {"message": str(ex)}})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        t_tok = time.time() - t0
        room = A.ctx - n_ids - 1 - ENGINE_SPARE
        if room < 1:
            return self._send(400, {"error": {"message": f"prompt of {n_ids} tokens exceeds the context of {A.ctx}",
                                              "type": "exceed_context_size_error"}})
        try:
            mx = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
        except (TypeError, ValueError):
            return self._send(400, {"error": {"message": "invalid max_tokens"}})
        mx = max(1, min(mx or A.ctx, room))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)
        req_id = uuid.uuid4().hex[:12]
        stream_flag = bool(body.get("stream"))
        stream = ChatStream(self, cid, created) if stream_flag else None
        started_mono = time.monotonic()
        queue_s = 0.0
        first_token_s = None
        think, content, calls, out = [], [], [], []
        acquired = False
        done = None
        recorded = False

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

        emb = None
        sent = False

        def record(state, finish, http_status, reused=0, n=0, prompt_ms=0.0, decode_ms=0.0,
                   timings=None, usage=None, error=None):
            nonlocal recorded
            if recorded:
                return
            recorded = True
            duration = time.monotonic() - started_mono
            rec = {"id": req_id, "path": "/v1/chat/completions", "model": A.alias,
                   "started_at": t0, "time": time.time(), "state": state, "finish": finish,
                   "http_status": http_status, "stream": stream_flag,
                   "response_format": (body.get("response_format") or {}).get("type")
                   if isinstance(body.get("response_format"), dict) else None,
                   "prompt_tokens": n_ids, "reused": reused, "output_tokens": n,
                   "prompt_ms": round(prompt_ms, 1), "decode_ms": round(decode_ms, 1),
                   "decode_tok_s": round(n / (decode_ms / 1000), 1) if n and decode_ms > 0 else None,
                   "duration_s": round(duration, 2), "wallclock_s": round(duration, 2),
                   "queue_s": round(queue_s, 3), "load_s": 0.0,
                   "first_token_s": first_token_s,
                   "hit_rate": None, "pcie_share": 0, "projection": 0,
                   "usage": usage, "timings": timings, "error": error}
            record_request(rec)
        try:
            if stream:
                stream.start()
            service()
            acquired = LOCK.acquire(blocking=False)
            queue_start = time.monotonic()
            queued_flag = False
            if not acquired:
                with STATUS_LOCK:
                    STATE["queued"] += 1
                queued_flag = True
            try:
                limit = time.monotonic() + QUEUE_SECONDS
                while not acquired:
                    if time.monotonic() > limit:
                        raise TimeoutError("timed out waiting for the engine")
                    service()
                    acquired = LOCK.acquire(timeout=1)
            finally:
                if queued_flag:
                    with STATUS_LOCK:
                        STATE["queued"] = max(0, STATE["queued"] - 1)
            queue_s = time.monotonic() - queue_start
            with STATUS_LOCK:
                STATE.update(busy=True, n_total=n_ids, n_cache=0, n_done=0, n_decoded=0, t_start=time.time(),
                             max_tokens=mx, first_token=0.0, phase=None, prefill_tok_s_mean=None)
                STATE["requests"] += 1
                RATE.clear()
            if used:
                emb = VIS.embeddings(used, service)
            ENGINE.send(gen_line(ids, mx, body, emb, keys))
            sent = True
            pp = Parts()
            stopped = False
            while done is None:
                line = ENGINE.line(1.0)
                if line is None:
                    try:
                        service()
                    except ClientDisconnected:
                        if not stopped:
                            ENGINE.send("STOP")
                            stopped = True
                        if not stream:
                            raise
                    continue
                if line.startswith("T "):
                    tok = int(line[2:])
                    out.append(tok)
                    now = time.time()
                    with STATUS_LOCK:
                        if not STATE["first_token"]:
                            STATE["first_token"] = now
                            STATE["phase"] = "writing"
                            if first_token_s is None:
                                first_token_s = round(time.monotonic() - started_mono, 3)
                        STATE["n_decoded"] = len(out)
                        RATE.append((now, len(out)))
                    for kind, val in pp.feed(tok):
                        if stream and not stopped:
                            try:
                                stream.part(kind, val)
                            except ClientDisconnected:
                                ENGINE.send("STOP")
                                stopped = True
                        if kind == "tool":
                            calls.append(val)
                        else:
                            (think if kind == "r" else content).append(val)
                elif line.startswith("RESUME "):
                    with STATUS_LOCK:
                        STATE["n_cache"] = int(line.split()[1])
                elif line.startswith("PP "):
                    p = line.split()
                    with STATUS_LOCK:
                        STATE["n_done"] = int(p[1]) - STATE["n_cache"]
                        elapsed = max(1e-6, time.time() - STATE["t_start"])
                        STATE["prefill_tok_s_mean"] = STATE["n_done"] / elapsed if STATE["n_done"] > 0 else 0.0
                    if stream and not stopped:
                        try:
                            stream.keepalive()
                        except ClientDisconnected:
                            ENGINE.send("STOP")
                            stopped = True
                    elif not stopped and self._gone(False):
                        ENGINE.send("STOP")
                        stopped = True
                elif line.startswith("DONE "):
                    done = line.split()
                elif line.startswith("ERR "):
                    raise RuntimeError("engine: " + line[4:])
            for kind, val in pp.finish():
                if stream and not stopped:
                    stream.part(kind, val)
                if kind == "tool":
                    calls.append(val)
                else:
                    (think if kind == "r" else content).append(val)
            if stopped:
                raise ClientDisconnected
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused>
            n, prompt_ms, decode_ms, fin, reused = int(done[1]), float(done[3]), float(done[4]), done[5], int(done[8])
            finish = "tool_calls" if calls else ("stop" if fin == "stop" else "length" if fin == "length" else "stop")
            read = n_ids - reused
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": prompt_ms, "prompt_per_second": read / max(prompt_ms / 1000, 1e-9),
                       "predicted_n": n, "predicted_ms": decode_ms, "predicted_per_second": n / max(decode_ms / 1000, 1e-9),
                       "draft_n": 0, "draft_n_accepted": 0}
            usage = {"prompt_tokens": n_ids, "completion_tokens": n, "total_tokens": n_ids + n,
                     "prompt_tokens_details": {"cached_tokens": reused}}
            with STATUS_LOCK:
                TOTALS["prompt_tokens"] += read
                TOTALS["prompt_seconds"] += prompt_ms / 1000
                TOTALS["cached_tokens"] += reused
                TOTALS["predicted"] += n
                TOTALS["predicted_seconds"] += decode_ms / 1000
                LAST_TIMINGS = dict(timings, at=int(time.time()))
            print(f"m5n_server: request: prompt {n_ids} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
                  f"tokenize {1000 * t_tok:.0f} ms, {n} written in {decode_ms / 1000:.1f} s ({timings['predicted_per_second']:.1f} tok/s), "
                  f"{len(calls)} tool calls, {fin}", file=sys.stderr, flush=True)
            record("completed", finish, 200, reused=reused, n=n, prompt_ms=prompt_ms, decode_ms=decode_ms,
                   timings=timings, usage=usage)
            if stream:
                stream.event({}, finish, usage=usage, timings=timings)
                stream.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "".join(content).strip() or (None if calls else ""),
                       "reasoning_content": "".join(think).strip()}
            if calls:
                message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in calls]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": A.alias,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                    "usage": usage, "timings": timings})
        except ClientDisconnected:
            self.close_connection = True
            print("m5n_server: the client left", file=sys.stderr, flush=True)
            if acquired:
                if sent and done is None:   # the engine's reply to the STOP, so the next request starts clean
                    t_end = time.monotonic() + 600
                    while time.monotonic() < t_end:
                        line = ENGINE.line(1.0)
                        if line and (line.startswith("DONE ") or line.startswith("ERR ")):
                            break
                record("completed", "cancel", 200, reused=int(STATE.get("n_cache") or 0), n=len(out))
        except Exception as ex:
            print(f"m5n_server: failed: {ex}", file=sys.stderr, flush=True)
            if acquired:
                record("error", "error", 500, reused=int(STATE.get("n_cache") or 0), n=len(out),
                       error={"message": str(ex)})
            if stream:
                try:
                    stream.data({"error": {"message": str(ex)}})
                except ClientDisconnected:
                    pass
                return
            return self._send(500, {"error": {"message": str(ex)}})
        finally:
            if acquired:
                with STATUS_LOCK:
                    STATE.update(busy=False, phase=None, first_token=0.0, prefill_tok_s_mean=None)
                LOCK.release()
            if emb:
                try:
                    os.unlink(emb)
                except OSError:
                    pass


def _stop(*_):
    try:
        if TELEMETRY is not None:
            TELEMETRY.close()
        if VIS is not None:
            for p in list(VIS.p.values()):
                try:
                    p.terminate()
                except OSError:
                    pass
        if ENGINE:
            ENGINE.p.terminate()
        if TOK.p:
            TOK.p.terminate()
        if VIS:
            shutil.rmtree(VIS.dir, ignore_errors=True)
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    load_shared()
    if not A.no_webui and not os.path.isfile(os.path.join(WEB_ROOT, "index.html")):
        print(f"m5n_server: WARNING: web app not found at {WEB_ROOT}; / will answer 404", file=sys.stderr, flush=True)
    if Telemetry is not None:
        try:
            raw_gpus = os.environ.get("M5N_GPU_INDICES", "0,1,2")
            indices = [int(x) for x in raw_gpus.split(",") if x.strip() != ""] or [0, 1, 2]
        except ValueError:
            indices = [0, 1, 2]
        try:
            TELEMETRY = Telemetry(extra=lambda: {"tok_s": round(_tok_s(), 2), "tok_s_mean": round(_tok_s_mean(), 2),
                                                 "prefill_tok_s_mean": round(_prefill_tok_s_mean(), 2)},
                                  gpu_indices=indices)
        except Exception as ex:
            print(f"m5n_server: telemetry unavailable ({ex})", file=sys.stderr, flush=True)
    ENGINE = Engine()
    if A.mmproj:
        VIS = Vis()
    threading.Thread(target=lambda: TOK.ids("", False), daemon=True).start()   # the tokenizer up before the first request
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    webmsg = "web app at /" if not A.no_webui else "web UI off (--no-webui)"
    print(f"m5n_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}, {webmsg}", file=sys.stderr, flush=True)
    srv.serve_forever()
