import argparse
import hashlib
import http.client
import json
import math
import operator
import os
import platform
import re
import socket
import statistics
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter_ns as now
from urllib.parse import urlsplit

HOST = "127.0.0.1"
ANTH = "/v1/messages"
CHAT = "/v1/chat/completions"
PROFILES = ("claude_code", "openclaw", "aider")
HOP = {"host", "connection", "proxy-connection", "proxy-authenticate",
       "proxy-authorization", "keep-alive", "te", "trailer", "transfer-encoding",
       "upgrade", "content-length", "expect"}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def strict(data):
    def reject(value):
        raise ValueError("invalid JSON constant or duplicate key")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                reject(key)
            result[key] = value
        return result

    return json.loads(data, object_pairs_hook=unique, parse_constant=reject)


def parse_arguments(raw, anthropic):
    return {} if anthropic and raw == "" else strict(raw)


def validate(raw, schema, final=None, anthropic=True):
    try:
        args = parse_arguments(raw, anthropic)
        valid = True
    except (ValueError, TypeError, RecursionError):
        args, valid = None, False
    required = (schema or {}).get("required", [])
    empty = anthropic and final == {} and bool(required or (raw and args != {}))
    ok = None
    if schema is not None:
        props = schema.get("properties", {})
        if (set(schema) <= {"type", "properties", "required", "additionalProperties"}
                and schema.get("type") == "object"
                and isinstance(schema.get("additionalProperties", True), bool)
                and all(p == {"type": "string"} for p in props.values())):
            ok = (isinstance(args, dict) and set(required) <= args.keys()
                  and (schema.get("additionalProperties", True) or args.keys() <= props.keys())
                  and all(isinstance(v, str) for k, v in args.items() if k in props))
    return args, dict(raw_json_valid=valid, schema_valid=ok if valid else False,
                      silent_empty_coercion=empty, final_observed=final is not None,
                      final_mismatch=final is not None and (not valid or final != args),
                      required_empty=bool(required and args == {}),
                      arguments_sha256=digest(raw.encode("utf-8", "surrogatepass")))


def percentile(values, pct):
    return sorted(values)[math.ceil(len(values) * pct / 100) - 1] if values else None


def gaps(times):
    return [(b - a) / 1e6 for a, b in zip(times, times[1:])]


class Stream:
    def __init__(self, path, body):
        self.anth = path == ANTH
        self.schemas = {}
        for tool in body.get("tools", []):
            tool = tool.get("function", tool)
            if "name" in tool:
                self.schemas[tool["name"]] = tool.get("input_schema", tool.get("parameters"))
        self.pending = b""
        self.times, self.calls, self.errors = [], {}, []
        self.text, self.end, self.stop = "", None, None
        self.usage, self.timings = {}, {}

    def call(self, index):
        return self.calls.setdefault(index, dict(id="", name="", raw="", final=None))

    def feed(self, data, ts):
        self.pending += data
        while True:
            sep = re.search(rb"\r\n\r\n|\n\n|\r\r|\r\n\n|\n\r\n", self.pending)
            if not sep:
                return
            frame, self.pending = self.pending[:sep.start()], self.pending[sep.end():]
            lines = [line[5:].removeprefix(b" ") for line in frame.splitlines()
                     if line.startswith(b"data:")]
            if not lines:
                continue
            raw = b"\n".join(lines)
            try:
                if self.end is not None:
                    self.errors.append("data_after_stop")
                elif raw == b"[DONE]" and not self.anth:
                    self.end = ts
                else:
                    self.event(strict(raw), ts)
            except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
                self.errors.append("bad_sse_event")

    def event(self, e, ts):
        kind = e.get("type")
        if e.get("error") is not None or kind == "error":
            self.errors.append("stream_error")
        msg = e.get("message", {})
        self.usage.update(msg.get("usage") or {})
        self.usage.update(e.get("usage") or {})
        self.timings.update(e.get("timings") or {})
        mark = False
        if self.anth:
            i = e.get("index", 0)
            block = e.get("content_block", {})
            d = e.get("delta", {})
            if kind == "content_block_start" and block.get("type") == "tool_use":
                self.call(i).update(id=block["id"], name=block["name"])
            elif kind == "content_block_delta":
                chunk = d.get("partial_json", "")
                if d.get("type") == "input_json_delta":
                    self.call(i)["raw"] += chunk
                self.text += d.get("text", "")
                mark = chunk or d.get("thinking") or d.get("text")
            elif kind == "content_block_stop":
                if "input" in block or "input" in e:
                    self.call(i)["final"] = block.get("input", e.get("input"))
            elif kind == "message_delta":
                self.stop = d.get("stop_reason")
            elif kind == "message_stop":
                self.end = ts
            for j, b in enumerate(msg.get("content", []) or []):
                if kind != "message_start" and b.get("type") == "tool_use":
                    match = next((v for v in self.calls.values() if v["id"] == b["id"]), None)
                    c = match if match is not None else self.call(j)
                    c.update(id=b["id"], name=b["name"], final=b.get("input"))
        else:
            for choice in e.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                self.stop = choice.get("finish_reason") or self.stop
                d = choice.get("delta", {})
                self.text += d.get("content") or ""
                mark = mark or d.get("content") or d.get("reasoning_content")
                for item in d.get("tool_calls") or []:
                    c = self.call(item["index"])
                    f = item.get("function", {})
                    c["id"] += item.get("id") or ""
                    c["name"] += f.get("name") or ""
                    c["raw"] += f.get("arguments") or ""
                    mark = mark or f.get("arguments")
        if mark:
            self.times.append(ts)

    def final_only(self, data):
        message = strict(data)
        self.usage = message.get("usage", {})
        self.stop = message.get("stop_reason")
        self.timings = message.get("timings", {})
        for i, block in enumerate(message.get("content", [])):
            if block.get("type") == "tool_use":
                self.call(i).update(id=block["id"], name=block["name"],
                                    final=block["input"], final_only=True)

    def report(self, req):
        calls = []
        for index, c in sorted(self.calls.items()):
            _, check = validate(c["raw"], self.schemas.get(c["name"]), c["final"], self.anth)
            if c.get("final_only"):
                _, check = validate(encode(c["final"]).decode(), self.schemas.get(c["name"]), c["final"])
                check.update(raw_json_valid=None, arguments_sha256=None, final_mismatch=None)
            if c["name"] not in self.schemas:
                check["schema_valid"] = False
            calls.append(dict(index=index, name=c["name"], **check))
        t, u = self.timings, self.usage
        cached = u.get("cache_read_input_tokens", (u.get("prompt_tokens_details") or {}).get("cached_tokens"))
        count = t.get("predicted_n", u.get("output_tokens", u.get("completion_tokens")))
        cache, prompt = t.get("cache_n"), t.get("prompt_n")
        rate = 100 * cache / (cache + prompt) if None not in (cache, prompt) and cache + prompt else None
        first = self.times[0] if self.times else None
        intervals = gaps(self.times)
        return dict(t_req_ns=req, t_first_ns=first, t_chunk_ns=self.times, t_end_ns=self.end,
                    ttft_ms=(first - req) / 1e6 if first else None,
                    total_turn_ms=(self.end - req) / 1e6 if self.end else None,
                    itl_p50_ms=percentile(intervals, 50), itl_p99_ms=percentile(intervals, 99),
                    usage=u, timings=t, stop_reason=self.stop, tool_calls=calls,
                    tokens=dict(cache_n=cache, prompt_n=prompt, predicted_n=count,
                                usage_cached_tokens=cached, kv_prefix_hit_rate_pct=rate),
                    errors=self.errors.copy())


class LocalHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def body(self):
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            data = bytearray()
            while True:
                n = int(self.rfile.readline(8192).split(b";")[0], 16)
                if n == 0:
                    while self.rfile.readline(8192) not in (b"\r\n", b""):
                        pass
                    return bytes(data)
                if n < 0 or len(data) + n > 32 << 20:
                    raise ValueError("oversized request")
                data.extend(self.rfile.read(n))
                if self.rfile.read(2) != b"\r\n":
                    raise ValueError("chunk framing")
        n = int(self.headers.get("Content-Length", 0))
        if not 0 <= n <= 32 << 20:
            raise ValueError("oversized request")
        return self.rfile.read(n)


def classify(path, obj):
    if path.endswith(("/count_tokens", "/input_tokens")):
        return "side_channel_count_tokens"
    if "haiku" in str(obj.get("model", "")).lower():
        return "side_channel_haiku"
    if path in (ANTH, CHAT) and obj.get("messages"):
        return "primary_agent_turn"
    return "side_channel_other"


class Proxy(LocalHandler):
    def do_POST(self):
        self.close_connection = True
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or not re.fullmatch(
                r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?", hosts[0], re.I | re.ASCII):
            self.send_error(403, "Loopback Host required")
            return
        path = urlsplit(self.path).path
        upstream = http.client.HTTPConnection(HOST, self.server.upstream_port, timeout=self.server.timeout_s)
        row = dict(endpoint=path, http_status=None, errors=[], tool_calls=[], t_chunk_ns=[],
                   request_class="side_channel_other")
        sent = False
        try:
            body = self.body()
            try:
                obj = strict(body) if body else {}
            except ValueError:
                obj = {}
            if not isinstance(obj, dict):
                obj = {}
            row.update(request_class=classify(path, obj), request_sha256=digest(body))
            skip = HOP | {s.strip().lower() for s in self.headers.get("Connection", "").split(",")}
            upstream.putrequest(self.command, self.path, skip_accept_encoding=True)
            for name, value in self.headers.items():
                if name.lower() not in skip:
                    upstream.putheader(name, value)
            if body or self.command == "POST":
                upstream.putheader("Content-Length", str(len(body)))
            upstream.endheaders(body)
            req = now()
            row["t_req_ns"] = req
            with upstream.getresponse() as r:
                row.update(http_status=r.status, t_hdr_ns=now())
                self.send_response_only(r.status, r.reason)
                skip = HOP | {s.strip().lower() for s in r.getheader("Connection", "").split(",")}
                for name, value in r.getheaders():
                    if name.lower() not in skip:
                        self.send_header(name, value)
                self.send_header("Connection", "close")
                self.end_headers()
                sent = True
                sse = "text/event-stream" in r.getheader("Content-Type", "").lower()
                stream = None
                if sse and r.getheader("Content-Encoding", "identity") == "identity":
                    stream = Stream(path, obj)
                elif sse:
                    row["errors"].append("encoded_stream_unmeasured")
                inspect_final = (not sse and path == ANTH and r.status == 200 and
                                 r.getheader("Content-Encoding", "identity") == "identity")
                final = bytearray()
                response_hash = hashlib.sha256()
                while data := r.read1(65536):
                    ts = now()
                    self.wfile.write(data)
                    response_hash.update(data)
                    if stream:
                        stream.feed(data, ts)
                    elif inspect_final:
                        if len(final) + len(data) > 4 << 20:
                            row["errors"].append("final_too_large")
                            inspect_final = False
                        else:
                            final.extend(data)
                row["response_sha256"] = response_hash.hexdigest()
                if stream:
                    row.update(stream.report(req))
                    if not stream.end:
                        row["errors"].append("missing_terminator")
                    if not stream.times and not (stream.anth and row["tool_calls"] and
                                                 all(c["schema_valid"] for c in row["tool_calls"])):
                        row["errors"].append("missing_delta")
                else:
                    if inspect_final:
                        parsed = Stream(path, obj)
                        parsed.final_only(final)
                        row.update(parsed.report(req))
                    if obj.get("stream") and path in (ANTH, CHAT):
                        row["errors"].append("expected_sse")
                if r.length:
                    row["errors"].append("truncated_response")
        except Exception as exc:
            row["errors"].append(type(exc).__name__)
        finally:
            upstream.close()
            with self.server.lock:
                if self.server.trace:
                    with self.server.trace.open("ab") as fh:
                        fh.write(encode(row) + b"\n")
                else:
                    self.server.rows.append(row)
        if not sent:
            self.send_error(502, "Upstream unavailable")

    do_GET = do_POST


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"


@contextmanager
def serve(handler, port=0, **attrs):
    with LocalServer((HOST, port), handler) as server:
        server.rows, server.lock, server.trace, server.timeout_s = [], threading.Lock(), None, 600
        vars(server).update(attrs)
        worker = threading.Thread(target=server.serve_forever, args=(0.03,), daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def post(server, path, body, timeout=600):
    timer = None
    conn = http.client.HTTPConnection(HOST, server.server_port, timeout=timeout)
    try:
        conn.connect()
        def interrupt():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        sock = conn.sock
        timer = threading.Timer(timeout, interrupt)
        timer.daemon = True
        timer.start()
        conn.request("POST", path, body, {"Content-Type": "application/json",
                     "Accept-Encoding": "identity", "anthropic-version": "2023-06-01",
                     "Authorization": "Bearer chonk", "x-api-key": "chonk"})
        with conn.getresponse() as r:
            return r.status, r.read()
    finally:
        if timer:
            timer.cancel()
        conn.close()


SOURCE = "def parts(n):\n    return n / 60, n // 60\n"
TESTS = """from units import parts
assert type(parts(120)[0]) is int and parts(120)[0] == 2
assert parts(125) == (2, 5)
"""
PHASES = [
    ("Grep", "Find parts with pattern 'parts'."),
    ("Read", "Read units.py."),
    ("Read", "Read test_units.py."),
    ("Bash", "Run pytest -k whole to reproduce the failure."),
    ("Edit", "Fix only the minutes expression. Keep the seconds expression unchanged."),
    ("Bash", "Run pytest to check both cases."),
    ("Edit", "Fix only the remaining seconds expression."),
    ("Bash", "Summarize the root cause briefly and run pytest for final verification."),
]
KEYS = dict(Grep=["pattern"], Read=["file_path"], Bash=["command"],
            Edit=["file_path", "old_string", "new_string"])
NAMES = dict(Grep="rg_search", Read="fs_read", Bash="shell_exec", Edit="fs_patch")
SYSTEM = ("Repair parts(n) in units.py. Return integer minutes and leftover seconds "
          "for nonnegative integer n. Keep the exact two-expression format "
          "'return n OP 60, n OP 60' using /, // or %. Follow one step per turn. "
          "Use exact relative filenames. No other files or commands are available.")


def oracle(source, whole=False, hidden=False):
    match = re.fullmatch(r"def parts\(n\):\n    return n (//|/|%) 60, n (//|/|%) 60\n?", source)
    if not match:
        raise ValueError("unsupported source format")
    ops = {"//": operator.floordiv, "/": operator.truediv, "%": operator.mod}
    cases = [120] if whole else [120, 125]
    if hidden:
        cases += [0, 1, 59, 60, 61, 3599, 3600, 10**20 + 3]
    for n in cases:
        got = tuple(ops[op](n, 60) for op in match.groups())
        if whole:
            if type(got[0]) is not int or got[0] != n // 60:
                return 1, f"FAIL parts({n}) minutes returned {got[0]!r}, expected integer {n // 60}"
        elif got != divmod(n, 60) or any(type(x) is not int for x in got):
            return 1, f"FAIL parts({n}) returned {got}, expected integer {divmod(n, 60)}"
    return 0, f"{len(cases)} passed"


def execute(turn, args, source):
    kind = PHASES[turn - 1][0]
    if kind == "Grep" and args["pattern"] == "parts":
        return source, 0, "units.py:1:def parts(n):\ntest_units.py:1:from units import parts"
    if kind == "Read" and args["file_path"] == ("units.py" if turn == 2 else "test_units.py"):
        return source, 0, source if turn == 2 else TESTS
    if kind == "Bash" and args["command"] == ("pytest -k whole" if turn == 4 else "pytest"):
        return source, *oracle(source, whole=turn == 4)
    if kind == "Edit" and args["file_path"] == "units.py":
        old, new = args["old_string"], args["new_string"]
        if old and old != new and source.count(old) == 1:
            changed = source.replace(old, new, 1)
            oracle(changed)
            if turn == 5 and (oracle(changed, whole=True)[0] or not oracle(changed)[0]):
                raise ValueError("primary edit must fix only whole minutes")
            return changed, 0, "Applied once.\n" + changed
    raise ValueError("invalid action or nonunique search")


def request(profile, model, history, turn, context):
    kind, task = PHASES[turn - 1]
    name = NAMES[kind] if profile == "openclaw" else kind
    if profile == "aider":
        task += ("\nReply only with units.py then a fenced block containing lines "
                 "<<<<<<< SEARCH, exact old lines, =======, new lines, >>>>>>> REPLACE."
                 if kind == "Edit" else
                 f"\nReply with a bare JSON object with string keys {KEYS[kind]} for {kind}.")
    else:
        task += f"\nCall {name} exactly once."
    if history and profile == "claude_code":
        history[-1]["content"].append({"type": "text", "text": task})
    else:
        history.append(dict(role="user", content=task))
    system = SYSTEM + ("\n" + context if context else "")
    cache = {"type": "ephemeral"}
    payload = dict(model=model, temperature=0, seed=42, max_tokens=1024,
                   stream=True, messages=history)
    tools = []
    for k, keys in KEYS.items():
        schema = dict(type="object", required=keys, additionalProperties=False,
                      properties={key: {"type": "string"} for key in keys})
        if profile == "claude_code":
            tools.append(dict(name=k, input_schema=schema))
        else:
            tools.append(dict(type="function", function=dict(name=NAMES[k], parameters=schema)))
    if profile == "claude_code":
        tools[-1]["cache_control"] = cache
        payload.update(system=[dict(type="text", text=system, cache_control=cache)], tools=tools,
                       tool_choice=dict(type="tool", name=name))
    else:
        payload.update(messages=[dict(role="system", content=system)] + history,
                       stream_options=dict(include_usage=True))
        if profile == "openclaw":
            payload.update(tools=tools, tool_choice=dict(type="function", function=dict(name=name)))
    return payload, name


def action(profile, name, turn, stream, row, history, source):
    kind = PHASES[turn - 1][0]
    if profile == "aider":
        if stream.calls:
            raise ValueError("unexpected tool delta")
        text = stream.text.strip()
        if kind == "Edit":
            m = re.fullmatch(r"units\.py\n\x60{3}(?:python)?\n<<<<<<< SEARCH\n(.*?)"
                             r"=======\n(.*?)>>>>>>> REPLACE\n\x60{3}", text, re.S)
            row["aider_applied"] = False
            if not m or text.count("<<<<<<< SEARCH") != 1:
                raise ValueError("bad hunk")
            args = dict(file_path="units.py", old_string=m[1], new_string=m[2])
        else:
            args = strict(text)
            if not isinstance(args, dict) or args.keys() != set(KEYS[kind]):
                raise ValueError("bad action")
        call = row
    else:
        if len(stream.calls) != 1:
            raise ValueError("expected one tool")
        c = next(iter(stream.calls.values()))
        call = row["tool_calls"][0]
        if (not c["id"] or c["name"] != name or not call["schema_valid"]
                or call["silent_empty_coercion"] or call["final_mismatch"]):
            raise ValueError("invalid tool arguments or final input")
        args = parse_arguments(c["raw"], stream.anth)
    start = now()
    try:
        source, code, output = execute(turn, args, source)
        call["exec_exit_code"] = code
    finally:
        row["tool_exec_ms"] = (now() - start) / 1e6
        call["exec_ms"] = row["tool_exec_ms"]
        expected_code = 1 if turn in (4, 6) else 0
        call["exec_success"] = call.get("exec_exit_code") == expected_code
    if profile == "aider":
        if kind == "Edit":
            row["aider_applied"] = True
        history.extend([dict(role="assistant", content=stream.text), dict(role="user", content=output)])
    elif profile == "claude_code":
        blocks = [dict(type="text", text=stream.text)] if stream.text else []
        blocks.append(dict(type="tool_use", id=c["id"], name=name, input=args))
        history.extend([dict(role="assistant", content=blocks), dict(role="user", content=[
            dict(type="tool_result", tool_use_id=c["id"], content=output, is_error=bool(code))])])
    else:
        tool = dict(type="function", id=c["id"], function=dict(name=name, arguments=c["raw"]))
        history.extend([dict(role="assistant", content=stream.text or None, tool_calls=[tool]),
                        dict(role="tool", tool_call_id=c["id"], content=output)])
    if turn == 4 and code == 0:
        raise ValueError("missing baseline failure")
    return source


def summary(rows, wall, failure, completed):
    turns = [r for r in rows if r["request_class"] == "primary_agent_turn"]
    first = turns[0] if turns else {}
    later = [r["ttft_ms"] for r in turns[1:8] if r.get("ttft_ms") is not None]
    itl = [gap for r in turns for gap in gaps(r["t_chunk_ns"])]
    calls = [c for r in turns for c in r["tool_calls"]]
    execs = [c["exec_success"] for c in calls + turns if "exec_success" in c]
    hunks = [r["aider_applied"] for r in turns if "aider_applied" in r]
    tokens = [r.get("tokens", {}) for r in turns]
    def total(key, items):
        if items and all(item.get(key) is not None for item in items):
            return sum(item[key] for item in items)

    def rate(seq):
        return 100 * sum(seq) / len(seq) if seq and None not in seq else None

    output = total("predicted_n", tokens)
    elapsed = total("total_turn_ms", turns)
    cache, prompt = total("cache_n", tokens[1:]), total("prompt_n", tokens[1:])
    hit = thrash = None
    if None not in (cache, prompt) and cache + prompt:
        hit = 100 * cache / (cache + prompt)
        if all(all(t.get(k) is not None for k in ("cache_n", "prompt_n", "predicted_n"))
               for t in tokens[:-1]):
            thrash = sum(b["cache_n"] < .8 * (a["cache_n"] + a["prompt_n"] + a["predicted_n"])
                         for a, b in zip(tokens, tokens[1:]))
    timings = [r.get("timings", {}) for r in turns]
    pre, dec = total("prompt_ms", timings), total("predicted_ms", timings)
    tools = sum(r.get("tool_exec_ms", 0) for r in turns)
    overhead = None if None in (pre, dec) else wall - (pre + dec + tools) / 1000
    result = dict(status="failed" if failure else "passed", failure=failure,
                  task_pass_at_1=int(not failure), turns_completed=completed,
                  session_stability_pass=completed == 8 and all(
                      not r["errors"] and r["http_status"] == 200 for r in turns),
                  side_channel_requests=len(rows) - len(turns), total_task_wall_s=wall,
                  wall_breakdown_s=dict(model_prefill_s=None if pre is None else pre / 1000,
                      model_decode_s=None if dec is None else dec / 1000, tool_exec_s=tools / 1000,
                      client_and_proxy_overhead_s=overhead),
                  turn1_cold_ttft_ms=first.get("ttft_ms"), turns_2_to_8_samples=len(later),
                  turn1_cold_prompt_tokens=first.get("tokens", {}).get("prompt_n"),
                  turn1_cold_prefill_tps=first.get("timings", {}).get("prompt_per_second"),
                  turns_2_to_8_ttft_median_ms=statistics.median(later) if later else None,
                  turns_2_to_8_ttft_p95_ms=percentile(later, 95),
                  itl_chunk_max_ms=max(itl, default=None), itl_chunk_samples=len(itl),
                  itl_stalls_gt_250ms=sum(x > 250 for x in itl),
                  itl_stalls_gt_1000ms=sum(x > 1000 for x in itl),
                  kv_prefix_hit_rate_turns_2_to_8_pct=hit, kv_cache_thrash_events=thrash,
                  total_output_tokens=output,
                  effective_inference_tps=1000 * output / elapsed if elapsed and output is not None else None,
                  tool_calls_total=len(calls), raw_json_valid_rate_pct=rate([c["raw_json_valid"] for c in calls]),
                  silent_empty_coercion_count=sum(c["silent_empty_coercion"] for c in calls),
                  final_input_observed_count=sum(c["final_observed"] for c in calls),
                  required_empty_count=sum(c["required_empty"] for c in calls),
                  tool_schema_valid_rate_pct=rate([c["schema_valid"] for c in calls]),
                  aider_edit_apply_rate_pct=rate(hunks), tool_exec_success_rate_pct=rate(execs))
    for pct in (50, 95, 99):
        result[f"itl_chunk_p{pct}_ms"] = percentile(itl, pct)
    return result


def run(port, profile, model, context="", mock=False, timeout=600):
    history, source, completed, failure = [], SOURCE, 0, None
    path = ANTH if profile == "claude_code" else CHAT
    with serve(Proxy, upstream_port=port) as proxy:

        start = now()
        try:
            for turn in range(1, 9):
                payload, name = request(profile, model, history, turn, context)
                remaining = timeout - (now() - start) / 1e9
                if remaining <= 0:
                    raise TimeoutError("session timeout")
                proxy.timeout_s = remaining
                status, raw = post(proxy, path, encode(payload), remaining)
                if (now() - start) / 1e9 >= timeout:
                    raise TimeoutError("session timeout")
                row = proxy.rows[-1]
                row["turn_index"] = turn
                if status != 200 or row["errors"] or row["request_class"] != "primary_agent_turn":
                    raise ValueError("HTTP, stream or classification failure")
                stream = Stream(path, payload)
                stream.feed(raw, now())
                if stream.errors or not stream.end or digest(raw) != row["response_sha256"]:
                    raise ValueError("client stream mismatch")
                source = action(profile, name, turn, stream, row, history, source)
                completed = turn
            if oracle(source, hidden=True)[0]:
                raise ValueError("final oracle failed")
            if (now() - start) / 1e9 > timeout:
                raise TimeoutError("session timeout")
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        wall = (now() - start) / 1e9
        with proxy.lock:
            rows = proxy.rows.copy()
        if failure and len(rows) < turn:
            rows.append(dict(turn_index=turn, endpoint=path, http_status=None,
                             request_class="primary_agent_turn", errors=["incomplete_request"],
                             t_chunk_ns=[], tool_calls=[]))
    return dict(schema_version="chonk_agentic_e2e_receipt_v1", run_id=uuid.uuid4().hex,
                harness_mode="deterministic_e2e", client_profile=profile, client_version="wire_driver_v1.0",
                evidence="mock_loopback" if mock else "local_wire_fixture", cache_state_verified=False,
                arm_id="mock" if mock else "unverified", fidelity_class=None,
                environment=dict(os=platform.system(), python=platform.python_version()),
                server=dict(model_name=model, port=port), harness_sha256=digest(Path(__file__).read_bytes()),
                task=dict(task_id="py_units_fixture", max_turns=8, seed=42, temperature=0,
                          manifest_sha256=digest(encode([SOURCE, TESTS, SYSTEM, PHASES, KEYS, context])),
                          context_sha256=digest(context.encode()), final_source_sha256=digest(source.encode())),
                summary=summary(rows, wall, failure, completed), turns=rows)


def write_receipt(path, result):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(json.dumps(result, indent=2, allow_nan=False).encode() + b"\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Mock(LocalHandler):
    def do_POST(self):
        body = self.body()
        self.server.seen.append(digest(body))
        if self.path.endswith("/count_tokens"):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        p = strict(body)
        turn = len(self.server.sent) + 1
        kind = PHASES[turn - 1][0]
        if self.server.fault == "final_only":
            data = encode(dict(content=[dict(type="tool_use", id="a", name="Grep", input={})]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if turn > 1:
            assert len(p["messages"]) > self.server.last_len
            if turn >= 5:
                assert "FAIL" in str(p["messages"])
        self.server.last_len = len(p["messages"])
        assert p["temperature"] == 0 and p["seed"] == 42 and p["stream"]
        first_fix = SOURCE.replace("n / 60", "n // 60")
        second_fix = first_fix.replace(", n // 60", ", n % 60")
        args = [
            dict(pattern="parts"), dict(file_path="units.py"), dict(file_path="test_units.py"),
            dict(command="pytest -k whole"),
            dict(file_path="units.py", old_string=SOURCE, new_string=first_fix),
            dict(command="pytest"),
            dict(file_path="units.py", old_string=first_fix, new_string=second_fix),
            dict(command="pytest"),
        ][turn - 1]
        raw = encode(args).decode()
        cid = f"call_{turn}"
        bad = self.server.fault
        if bad == "coerce":
            raw = '{"pattern":'
        if bad == "reject" and turn == 2:
            raw = '{"file_path":"test_units.py"}'
        self.send_response(500 if bad == "http" else 200)
        chunked = self.path == CHAT
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        sent = bytearray()

        def emit(obj):
            data = b": keepalive\r\ndata: " + (obj if isinstance(obj, bytes) else encode(obj)) + b"\r\n\r\n"
            sent.extend(data)
            for part in (data[:16], data[16:]):
                if chunked:
                    self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
                else:
                    self.wfile.write(part)

        t = dict(cache_n=0 if turn == 1 else (0 if bad == "evict" and turn == 4 else 1000 + (turn - 2) * 100),
                 prompt_n=1000 if turn == 1 else 98, predicted_n=2)
        if self.path == ANTH:
            emit(dict(type="message_start", message=dict(usage=dict(cache_read_input_tokens=t["cache_n"]))))
            emit(dict(type="content_block_start", index=1,
                      content_block=dict(type="tool_use", id=cid, name=kind, input={})))
        else:
            emit(dict(choices=[dict(delta=dict(role="assistant", content=""))]))
            if "tools" not in p and kind == "Edit":
                raw = ("units.py\n\x60\x60\x60python\n<<<<<<< SEARCH\n" + args["old_string"]
                       + "=======\n" + args["new_string"] + ">>>>>>> REPLACE\n\x60\x60\x60")
        time.sleep(.080 if turn == 1 else .004)
        for j, part in enumerate((raw[:5], raw[5:])):
            if j:
                time.sleep(.285 if turn == 6 and self.path == ANTH else .003)
            if self.path == ANTH:
                emit(dict(type="content_block_delta", index=1,
                          delta=dict(type="input_json_delta", partial_json=part)))
            else:
                if "tools" in p:
                    name = NAMES[kind]
                    tool = dict(index=0, function=dict(name=name[:2] if not j else name[2:], arguments=part))
                    if not j:
                        tool["id"] = cid
                    delta = dict(tool_calls=[tool])
                else:
                    delta = dict(content=part)
                emit(dict(choices=[dict(delta=delta)]))
        if self.path == ANTH:
            end = dict(type="content_block_stop", index=1)
            if bad == "coerce":
                end["content_block"] = dict(type="tool_use", input={})
            emit(end)
            emit(dict(type="message_delta", delta=dict(stop_reason="tool_use"),
                      usage=dict(output_tokens=2), timings=t))
            if bad != "truncated":
                emit(dict(type="message_stop"))
        else:
            emit(dict(choices=[dict(delta={}, finish_reason="tool_calls" if "tools" in p else "stop")],
                      usage=dict(completion_tokens=2, prompt_tokens_details=dict(cached_tokens=t["cache_n"])),
                      timings=t))
            emit(b"[DONE]")
        if chunked:
            self.wfile.write(b"0\r\n\r\n")
        self.server.sent.append(digest(sent))


def self_test():
    if not __debug__:
        raise RuntimeError("self-test needs assertions enabled")
    results = {}
    for profile, fault in [(p, f) for p in PROFILES for f in ("", "reject")] + [
            ("claude_code", "coerce"), ("claude_code", "truncated"),
            ("claude_code", "http"), ("openclaw", "evict")]:
        with serve(Mock, sent=[], seen=[], fault=fault, last_len=0) as mock:
            receipt = run(mock.server_port, profile, "test", mock=True)
        rows, s = receipt["turns"], receipt["summary"]
        assert [r["request_sha256"] for r in rows] == mock.seen
        assert [r["response_sha256"] for r in rows] == mock.sent
        if fault == "reject":
            assert s["status"] == "failed" and s["turns_completed"] == 1 and len(rows) == 2
            assert s["tool_exec_success_rate_pct"] == 50.0, s
            results[profile + "_reject"] = receipt
            continue
        results[fault or profile] = receipt
        if fault in ("coerce", "truncated", "http"):
            assert s["status"] == "failed" and s["task_pass_at_1"] == 0 and len(rows) == 1
            if fault == "coerce":
                assert s["silent_empty_coercion_count"] == 1 and s["raw_json_valid_rate_pct"] == 0
                assert s["tool_schema_valid_rate_pct"] == 0
            if fault == "truncated":
                assert "missing_terminator" in rows[0]["errors"]
            if fault == "http":
                assert rows[0]["http_status"] == 500
            continue
        assert s["status"] == "passed" and s["turns_completed"] == 8, s
        assert s["tool_exec_success_rate_pct"] == 100.0, s
        assert s["kv_cache_thrash_events"] == int(fault == "evict")
        assert all(len(r["t_chunk_ns"]) == 2 for r in rows)
        ttft = [(r["t_chunk_ns"][0] - r["t_req_ns"]) / 1e6 for r in rows]
        assert s["turn1_cold_ttft_ms"] == ttft[0] and ttft[0] >= 70
        assert s["turns_2_to_8_samples"] == 7 and ttft[0] > statistics.median(ttft[1:])
        assert s["turns_2_to_8_ttft_median_ms"] == sorted(ttft[1:])[3]
        assert s["turns_2_to_8_ttft_p95_ms"] == max(ttft[1:])
        assert s["itl_chunk_samples"] == 8
        assert s["itl_chunk_p99_ms"] == max((r["t_chunk_ns"][1] - r["t_chunk_ns"][0]) / 1e6 for r in rows)
        if profile == "claude_code":
            assert s["itl_chunk_p99_ms"] > 250 and s["itl_stalls_gt_250ms"] >= 1
        if profile != "aider":
            assert s["raw_json_valid_rate_pct"] == s["tool_schema_valid_rate_pct"] == 100
            assert s["silent_empty_coercion_count"] == 0
        else:
            assert s["aider_edit_apply_rate_pct"] == 100

    assert percentile(list(range(1, 101)), 99) == 99
    fragment = Stream(ANTH, {})
    for i, d in enumerate([dict(type="thinking_delta", thinking="a"),
                           dict(type="text_delta", text="\u00e9"),
                           dict(type="text_delta", text="")]):
        wire = b"data: " + encode(dict(type="content_block_delta", delta=d)) + b"\r\n\r\n"
        for byte in wire:
            fragment.feed(bytes([byte]), 100 + i)
    assert fragment.text == "\u00e9" and fragment.times == [100, 101]
    schema = dict(type="object", properties={"x": dict(type="string")}, required=["x"])
    for input_schema, expected in [(dict(type="object"), True), (schema, False)]:
        empty = Stream(ANTH, dict(tools=[dict(name="ping", input_schema=input_schema)]))
        empty.event(dict(type="content_block_start", index=0,
                         content_block=dict(type="tool_use", id="a", name="ping", input={})), 1)
        empty.event(dict(type="content_block_stop", index=0), 2)
        checked = empty.report(0)["tool_calls"][0]
        assert checked["raw_json_valid"] is True and checked["schema_valid"] is expected
    assert not validate("", dict(type="object"), anthropic=False)[1]["raw_json_valid"]
    for raw in ('{"x":NaN}', '{"x":"a","x":"b"}', '{"x":'):
        assert not validate(raw, schema)[1]["raw_json_valid"]
    assert not validate('{"x":"ok"}', schema)[1]["silent_empty_coercion"]
    assert validate("{}", schema, {})[1]["silent_empty_coercion"]
    assert not validate("{}", dict(type="object"), {})[1]["silent_empty_coercion"]
    assert not validate('{"x":1}', schema)[1]["schema_valid"]
    assert not validate("{}", schema)[1]["schema_valid"]
    stream = Stream(CHAT, {})
    stream.event(dict(error=None), 0)
    assert not stream.errors
    for i, fragments in enumerate([[(0, '{"a":'), (1, '{"b":')], [(1, '2}'), (0, '1}')]]):
        items = [dict(index=k, function=dict(arguments=f)) for k, f in fragments]
        data = encode(dict(choices=[dict(delta=dict(tool_calls=items))]))
        for byte in b"data: " + data + b"\n\n":
            stream.feed(bytes([byte]), i + 1)
    assert [strict(c["raw"]) for c in stream.calls.values()] == [{"a": 1}, {"b": 2}]
    assert stream.times == [1, 2]
    with serve(Mock, seen=[]) as mock, serve(Proxy, upstream_port=mock.server_port) as proxy:

        assert post(proxy, ANTH + "/count_tokens", b'{"messages": []}') == (200, b"{}")
        assert proxy.rows[0]["request_class"] == "side_channel_count_tokens"
    with serve(Mock, sent=[], seen=[], fault="final_only") as mock, serve(
            Proxy, upstream_port=mock.server_port) as proxy:
        payload, _ = request("claude_code", "test", [], 1, "")
        payload["stream"] = False
        code, body = post(proxy, ANTH, encode(payload))
        assert code == 200 and strict(body)["content"][0]["input"] == {}
        checked = proxy.rows[0]["tool_calls"][0]
        assert checked["silent_empty_coercion"] and not checked["schema_valid"]
        assert checked["raw_json_valid"] is None
    assert classify(ANTH, {"model": "claude-haiku"}) == "side_channel_haiku"
    s = results["claude_code"]["summary"]
    print("PASS 3 profiles x 8 turns, SSE and final-only coercion, truncation, HTTP 500, "
          "cache eviction, strict JSON, interleaved tools, side channels")
    print("Mock only | T1 %.3f ms | T2-8 median/p95 %.3f/%.3f ms | chunk p99 %.3f ms"
          % tuple(s[k] for k in ("turn1_cold_ttft_ms", "turns_2_to_8_ttft_median_ms",
                                "turns_2_to_8_ttft_p95_ms", "itl_chunk_p99_ms")))
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Loopback-only agentic coding benchmark. Python 3.11+, standard library.")
    parser.add_argument("mode", choices=["self-test", "run", "proxy"])
    parser.add_argument("--port", type=int, default=8080, help="loopback upstream")
    parser.add_argument("--listen", type=int, default=8090, help="loopback proxy")
    parser.add_argument("--profile", choices=PROFILES, default="claude_code")
    parser.add_argument("--model", default="chonk")
    parser.add_argument("--context", type=Path, help="optional UTF-8 context pack")
    parser.add_argument("--out", type=Path, help="JSON receipt, self-test bundle or proxy JSONL")
    args = parser.parse_args()
    if args.out and args.out.resolve() in {Path(__file__).resolve(),
                                          args.context.resolve() if args.context else None}:
        parser.error("output must differ from script and input")
    if args.mode == "self-test":
        results = self_test()
        if args.out:
            write_receipt(args.out, results)
            assert strict(args.out.read_bytes()) == results
        return 0
    if args.mode == "proxy":
        if args.port == args.listen:
            parser.error("upstream and listening ports must differ")
        with serve(Proxy, args.listen, trace=args.out or Path("turns.jsonl"),
                   upstream_port=args.port) as proxy:

            print(f"{HOST}:{proxy.server_port} -> {HOST}:{args.port}", flush=True)
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                return 0
    context = args.context.read_text(encoding="utf-8") if args.context else ""
    receipt = run(args.port, args.profile, args.model, context)
    write_receipt(args.out or "receipt.json", receipt)
    print(json.dumps(receipt["summary"], indent=2))
    return int(receipt["summary"]["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
