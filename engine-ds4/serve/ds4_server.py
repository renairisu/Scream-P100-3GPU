#!/usr/bin/env python3
"""ds4_server.py --port N [--host H] [--alias A] --model V4-00001-of-N.gguf [-c CTX] --engine ds4 --tok ds4_tok   (22 Dec 2026)

An OpenAI-compatible HTTP server for DeepSeek V4 Flash and V4.1 Flash on engine-ds4 (from engine-m5n's m5n_server.py), also answering what a
llama-server client asks: /health (503 while the engine loads), /props, /slots, /tokenize, /apply-template, /metrics, /v1/models and
/v1/chat/completions with and without "stream".

- The engine is `ds4 --serve --native MODEL --max-context CTX`, q4e's line protocol on its stdin / stdout: token ids only.
- The prompt is the GGUF's own Jinja chat template (it writes the BOS itself), rendered sandboxed. Tokens come from ds4_tok (llama.cpp's
  tokenizer, the vocabulary only, a process that stays up); text back from the GGUF's vocabulary (GPT-2 byte level).
- The reply: what comes before </think> streams as reasoning_content, the rest as content, a <DSML tool_calls> block (V4.1: <DSML calls>) as tool calls.
- Effort: reasoning_effort or chat_template_kwargs (reasoning_effort, enable_thinking, thinking): none / off -> no thinking, low .. high
  -> thinking, xhigh / max -> the template's maximum; none given: DS4_EFFORT (high).
- Web app: `/` serves the Strata page (serve/web, vendored from Strata v0.2.9, MIT) with JSON /metrics, /v1/status, /api/requests, /settings, /config, /mcp, /load and /unload. `--no-webui` serves the API only.
- Drafts: DS4_MTP=mtp.gguf (the model's draft head) with DS4_SPEC=1 draft a window (V4.1: 2), DS4_LOOKUP=3 for drafts from the conversation itself; the
  engine checks them in windows of up to 4 tokens (the reply is the same without them, only slower); 0: none.
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: DS4_TEMP (0.6) and DS4_TOP_P (0.95).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
"""
import argparse
import codecs
import collections
import ctypes
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

def ctx_arg(s):
    """-c: a count of positions, or 64k / 128k / 256k (k = 1024)"""
    t = s.strip().lower()
    n = int(t[:-1]) * 1024 if t.endswith("k") else int(t[:-1]) * 1048576 if t.endswith("m") else int(t)
    if not 1024 <= n <= 1048576:
        raise argparse.ArgumentTypeError(f"-c {s}: from 1024 to 1M positions")
    return n


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--alias", default="", help="the model's name for clients (none given: deepseek-v4-flash or deepseek-v4.1-flash)")
ap.add_argument("--model", required=True)
ap.add_argument("-c", "--ctx", type=ctx_arg, default=65536, help="64k (default), 128k, .. or a count of positions")
ap.add_argument("--engine", required=True, help="engine-ds4's ds4")
ap.add_argument("--tok", required=True, help="ds4_tok (the tokenizer that stays up)")
ap.add_argument("--no-webui", action="store_true", help="serve the API only, without the Strata browser web app")
ap.add_argument("--web-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"),
                help="the Strata web app's files (default: serve/web beside this script)")
ap.add_argument("--web-settings", default="", help="JSON file where the web app's shared Chat settings are kept")
A, _unknown = ap.parse_known_args()
WEB_ROOT = os.path.abspath(A.web_dir)

import jinja2  # noqa: E402
import jinja2.sandbox  # noqa: E402
try:  # the Monitor tab's hardware readings (serve/telemetry.py, from Strata v0.2.9)
    from telemetry import Telemetry  # noqa: E402
except Exception:
    Telemetry = None

EFFORT = {"none": "", "off": "", "false": "", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
          "maximum": "max", "true": "high", "on": "high"}
EFFORT_DEFAULT = os.environ.get("DS4_EFFORT", "high")
TEMP_DEFAULT = float(os.environ.get("DS4_TEMP", "0.6"))
LOOKUP = int(os.environ.get("DS4_LOOKUP", "3"))   # drafts a window from the conversation itself (0: none; 3: a window of 4)
TOP_P_DEFAULT = float(os.environ.get("DS4_TOP_P", "0.95"))
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25
PAGE_CSP = "frame-src 'none'"
# The engine (src/q4e_serve.cpp) refuses a GEN unless prompt + max_new + 8 fit the context: the server keeps the same
# 8 positions free, so a shortened answer is never refused, and a prompt with no room left gets a 400.
ENGINE_SPARE = 8


def gguf_tokenizer(path):
    """The tokenizer.* keys of a GGUF's header (a split model: its first file)."""
    sz = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    kv = {}
    with open(path, "rb") as f:
        def rd(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]

        def val(t):
            if t == 8:
                return f.read(rd("Q")).decode("utf-8", "replace")
            if t == 9:
                a, n = rd("I"), rd("Q")
                if a in sz:
                    b = struct.calcsize("<" + sz[a])
                    return list(struct.unpack(f"<{n}{sz[a]}", f.read(b * n)))
                return [val(a) for _ in range(n)]
            return rd(sz[t])

        if f.read(4) != b"GGUF":
            sys.exit(f"{path} is not a GGUF file")
        rd("I"), rd("Q")
        for _ in range(rd("Q")):
            k = f.read(rd("Q")).decode()
            v = val(rd("I"))
            if k.startswith("tokenizer."):
                kv[k] = v
    return kv


_kv = gguf_tokenizer(A.model)
TOKS = _kv["tokenizer.ggml.tokens"]
TYPES = _kv.get("tokenizer.ggml.token_type") or [1] * len(TOKS)
TEMPLATE = _kv["tokenizer.chat_template"]
EOS = _kv.get("tokenizer.ggml.eos_token_id", 1)
V41 = "\uff5c calls>" in TEMPLATE     # V4.1 writes its tool calls with other markers than V4
SPEC = int(os.environ.get("DS4_SPEC") or (2 if V41 else 1))       # drafts a window from the draft head, if DS4_MTP names its file (0: none)
A.alias = A.alias or ("deepseek-v4.1-flash" if V41 else "deepseek-v4-flash")
BOS_TEXT = TOKS[_kv.get("tokenizer.ggml.bos_token_id", 0)]
del _kv
T_THINK, T_THINK_END = TOKS.index("<think>"), TOKS.index("</think>")
SPECIAL = {i for i, t in enumerate(TYPES) if t in (3, 4)}   # control and user-defined tokens: their text as it stands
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
    return t.encode() if i in SPECIAL or any(ch not in BYTEDEC for ch in t) else bytes(BYTEDEC[ch] for ch in t)


# ------------------------------------------------------------------ the template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = _tojson
_env.filters["from_json"] = json.loads
_env.globals["raise_exception"] = _raise
TMPL = _env.from_string(TEMPLATE)


def _text(c):
    """A message's content as the template takes it: one string."""
    if c is None or isinstance(c, str):
        return c or ""
    if not isinstance(c, list):
        return json.dumps(c, ensure_ascii=False)
    out = []
    for p in c:
        if not isinstance(p, dict):
            out.append(str(p))
        elif p.get("type") in ("image_url", "image", "input_image"):
            raise ValueError("this model takes no pictures")
        elif p.get("type") != "thinking":
            out.append(p.get("text") or "")
    return ("\n\n" if V41 else "\n").join(out)


def clean_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        x = {"role": "system" if role == "developer" else role, "content": _text(m.get("content"))}
        if role == "assistant":
            x["reasoning_content"] = m.get("reasoning_content") or m.get("reasoning") or ""
            calls = []
            for tc in m.get("tool_calls") or []:
                fn = (tc or {}).get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {"arguments": args}
                calls.append({"id": (tc or {}).get("id") or "", "type": "function", "function": {"name": fn.get("name") or "", "arguments": args if isinstance(args, dict) else {"arguments": args}}})
            if calls:
                x["tool_calls"] = calls
        if role == "tool":
            x["tool_call_id"] = m.get("tool_call_id") or ""   # (the template puts the results in the calls' order)
        out.append(x)
    if not out:
        raise ValueError("no messages")
    return out


def effort_of(body):
    """'' (no thinking), 'low', 'high' or 'max'"""
    kw = body.get("chat_template_kwargs") or {}
    v = body.get("reasoning_effort")
    if v is None:
        v = kw.get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    for k in ("enable_thinking", "thinking"):
        if kw.get(k) is False:
            return ""
        if kw.get(k) is True and v is None:
            v = "high"
    return EFFORT.get(str(EFFORT_DEFAULT if v is None else v).lower(), "high")


def render(messages, tools, effort):
    tl = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type", "function") == "function":
            fn = t.get("function", t)
            tl.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                         "parameters": fn.get("parameters") or {}}})
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, thinking=bool(effort), reasoning_effort=effort or None,
                       bos_token=BOS_TEXT, eos_token=TOKS[EOS], add_generation_prompt=True)


# ------------------------------------------------------------------ the tokenizer (ds4_tok, kept up)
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
        b = text.encode("utf-8")
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                # no PR_SET_PDEATHSIG here: it fires when the THREAD that started the child ends (a request's), and the next
                # request found the tokenizer killed under it (19 Dec). ds4_tok ends by itself when its stdin closes.
                self.p = subprocess.Popen([A.tok, "--model", A.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                ready = self.p.stdout.readline()
                if not ready.startswith(b"ready"):
                    raise RuntimeError("ds4_tok did not start")
            self.p.stdin.write(f"{len(b)} {1 if bos else 0}\n".encode() + b)
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
        if not ans or ans[0] != b"ok":
            raise RuntimeError("ds4_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
        return [int(x) for x in ans[1:]]


TOK = Tok()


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
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx)]
        if LOOKUP > 0:   # 21 Dec: prompt-lookup drafts verified in windows of up to 4 tokens (the same tokens, faster on repeats)
            cmd += ["--lookup", str(LOOKUP)]
        if SPEC > 0 and os.environ.get("DS4_MTP"):   # 22 Dec: the model's draft head (tools/mtp_to_gguf.cpp)
            cmd += ["--spec", str(SPEC)]
        print("ds4_server: starting " + " ".join(cmd), file=sys.stderr, flush=True)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=_pdeath)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                STATE["ready"] = True
                print(f"ds4_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = self.p.wait()
        print(f"ds4_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
        os._exit(1)

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


ENGINE = None


def gen_line(ids, mx, body):
    kv = []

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
    return f"GEN {mx} {' '.join(kv)} {','.join(map(str, ids))}".replace("  ", " ")


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
D = "\uff5cDSML\uff5c"
CALLS, CALLS_END = (f"<{D} calls>", f"</{D} calls>") if V41 else (f"<{D}tool_calls>", f"</{D}tool_calls>")
I_ = " " if V41 else ""
RE_INVOKE = re.compile(f'<{D}{I_}invoke name="(.*?)">(.*?)</{D}{I_}invoke>', re.S)   # a call cut off by the length limit is dropped
RE_PARAM = re.compile(f'<{D}{I_}parameter name="(.*?)" string="(true|false)">(.*?)</{D}{I_}parameter>', re.S)


def parse_calls(text):
    out = []
    for name, inner in RE_INVOKE.findall(text):
        args = {}
        for k, is_str, v in RE_PARAM.findall(inner):
            if is_str == "false":
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            args[k] = v
        out.append(("tool", {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}))
    return out


class Parts:
    """The reply's tokens as ("r", reasoning), ("c", content), ("tool", call). The text before a tool block's marker is held back while
    it could still be the marker's start (with the blank lines the template puts before it)."""

    def __init__(self, thinking):
        self.mode = "r" if thinking else "c"
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.buf = ""
        self.started = False

    def _content(self, out, final=False):
        i = self.buf.find(CALLS)
        if i >= 0:
            head, self.buf, self.mode = self.buf[:i].rstrip("\n"), self.buf[i + len(CALLS):], "t"
        elif final:
            head, self.buf = self.buf, ""
        else:
            keep = 0
            for k in range(min(len(CALLS) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(CALLS[:k]):
                    keep = k
                    break
            end = len(self.buf) - keep
            while end > 0 and self.buf[end - 1] == "\n":
                end -= 1
            head, self.buf = self.buf[:end], self.buf[end:]
        if not self.started:   # the answer's first characters after </think>: no leading blank lines
            head = head.lstrip("\n")
        if head:
            self.started = True
            out.append(("c", head))
        if self.mode == "t":
            self._calls(out, final)

    def _calls(self, out, final=False):
        i = self.buf.find(CALLS_END)
        if i >= 0 or final:
            out += parse_calls(self.buf if i < 0 else self.buf[:i])
            self.buf, self.mode = "" if i < 0 else self.buf[i + len(CALLS_END):], "c"
            if self.buf:
                self._content(out, final)

    def _text(self, t, out, final=False):
        if self.mode == "r":
            if t:
                out.append(("r", t))
            return
        self.buf += t
        (self._content if self.mode == "c" else self._calls)(out, final)

    def feed(self, tok):
        out = []
        if tok == EOS:
            return out
        if tok in (T_THINK, T_THINK_END):
            self._text(self.dec.decode(b"", final=True), out)
            self.dec = codecs.getincrementaldecoder("utf-8")("replace")
            if self.mode == "r" and tok == T_THINK_END:
                self.mode = "c"
            elif self.mode == "c" and tok == T_THINK and not self.started:
                self.mode = "r"
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._text(self.dec.decode(b"", final=True), out, True)
        return out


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
            print(f"ds4_server: shared Chat settings from {A.web_settings}: {SHARED}", file=sys.stderr, flush=True)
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
        print(f"ds4_server: could not save shared settings: {e}", file=sys.stderr, flush=True)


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
    engine = {"model": A.alias, "max_context": A.ctx, "images": False, "kv": "fp16", "kv_resident": None, "cvec": 0}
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
        "engine": "ds4",
        "started": int(STARTED_AT), "uptime_s": int(now - STARTED_AT),
        "cache_max_tokens": A.ctx, "context": {"native": A.ctx, "max_positions": A.ctx},
        "concurrency": {"serving": 1, "requested": 1},
        "dialects": ["/v1/chat/completions"],
        "vision": {"enabled": False, "available": False, "error": None},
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
                    "images": False, "api_key": False, "image_generation": False, "loaded": loaded, "service": "strata"}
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
                                    "chat_template": TEMPLATE, "build_info": "ds4",
                                    "modalities": {"vision": False, "audio": False},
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
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "ds4",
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
                return self._send(200, {"prompt": render(body.get("messages") or [], body.get("tools"), effort_of(body))})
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
            print("ds4_server: other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "ds4_server: other apps use their own settings again", file=sys.stderr, flush=True)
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
            effort = effort_of(body)
            ids = TOK.ids(render(body.get("messages") or [], tools, effort), False)
        except jinja2.exceptions.TemplateError as ex:
            return self._send(400, {"error": {"message": f"chat template: {ex}"}})
        except ValueError as ex:
            return self._send(400, {"error": {"message": str(ex)}})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        t_tok = time.time() - t0
        n_ids = len(ids)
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
        sent = False

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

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
                   "draft_n": (timings or {}).get("draft_n"), "draft_n_accepted": (timings or {}).get("draft_n_accepted"),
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
            ENGINE.send(gen_line(ids, mx, body))
            sent = True
            pp = Parts(bool(effort))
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
            finish = "length" if fin == "length" else "tool_calls" if calls else "stop"
            read = n_ids - reused
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": prompt_ms, "prompt_per_second": read / max(prompt_ms / 1000, 1e-9),
                       "predicted_n": n, "predicted_ms": decode_ms, "predicted_per_second": n / max(decode_ms / 1000, 1e-9),
                       "draft_n": int(done[7]), "draft_n_accepted": int(done[6])}
            usage = {"prompt_tokens": n_ids, "completion_tokens": n, "total_tokens": n_ids + n,
                     "prompt_tokens_details": {"cached_tokens": reused}}
            with STATUS_LOCK:
                TOTALS["prompt_tokens"] += read
                TOTALS["prompt_seconds"] += prompt_ms / 1000
                TOTALS["cached_tokens"] += reused
                TOTALS["predicted"] += n
                TOTALS["predicted_seconds"] += decode_ms / 1000
                LAST_TIMINGS = dict(timings, at=int(time.time()))
            print(f"ds4_server: request: prompt {n_ids} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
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
            print("ds4_server: the client left", file=sys.stderr, flush=True)
            if acquired and sent and done is None:   # the engine's reply to the STOP, so the next request starts clean
                t_end = time.monotonic() + 600
                while time.monotonic() < t_end:
                    line = ENGINE.line(1.0)
                    if line and (line.startswith("DONE ") or line.startswith("ERR ")):
                        break
            if acquired:
                record("completed", "cancel", 200, reused=int(STATE.get("n_cache") or 0), n=len(out))
        except Exception as ex:
            print(f"ds4_server: failed: {ex}", file=sys.stderr, flush=True)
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


def _stop(*_):
    try:
        if TELEMETRY is not None:
            TELEMETRY.close()
        if ENGINE:
            ENGINE.p.terminate()
        if TOK.p:
            TOK.p.terminate()
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    load_shared()
    if not A.no_webui and not os.path.isfile(os.path.join(WEB_ROOT, "index.html")):
        print(f"ds4_server: WARNING: web app not found at {WEB_ROOT}; / will answer 404", file=sys.stderr, flush=True)
    if Telemetry is not None:
        try:
            raw_gpus = os.environ.get("DS4_GPU_INDICES", "0,1,2")
            indices = [int(x) for x in raw_gpus.split(",") if x.strip() != ""] or [0, 1, 2]
        except ValueError:
            indices = [0, 1, 2]
        try:
            TELEMETRY = Telemetry(extra=lambda: {"tok_s": round(_tok_s(), 2), "tok_s_mean": round(_tok_s_mean(), 2),
                                                 "prefill_tok_s_mean": round(_prefill_tok_s_mean(), 2)},
                                  gpu_indices=indices)
        except Exception as ex:
            print(f"ds4_server: telemetry unavailable ({ex})", file=sys.stderr, flush=True)
    ENGINE = Engine()
    threading.Thread(target=lambda: TOK.ids("", False), daemon=True).start()   # the tokenizer up before the first request
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    webmsg = "web app at /" if not A.no_webui else "web UI off (--no-webui)"
    print(f"ds4_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}, {webmsg}", file=sys.stderr, flush=True)
    srv.serve_forever()
