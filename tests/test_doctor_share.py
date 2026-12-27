import hashlib
import io
import json
from pathlib import Path
import sys
import tokenize

from jsonschema import Draft202012Validator, ValidationError
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chonk_launch as cl


def closed(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def nullable(kind, **rules):
    return {"type": [kind, "null"], **rules}


COUNT = nullable("integer", minimum=0)
GIB = nullable("number", minimum=0)
RATE = {"type": "number", "exclusiveMinimum": 0}
TOK = {"type": "integer", "minimum": 1}
ROW = closed(in_tok=TOK, out_tok=TOK, prefill_tps=RATE, decode_tps=RATE,
             wall_tps=RATE, wall_s=RATE, peak_rss_gib=GIB)
PAIR = {"oneOf": [ROW, {"type": "null"}]}
SCHEMA = closed(
    schema={"const": "chonk.receipt.v1"}, mode={"enum": ["hardware", "snapshot", "bench"]},
    build_sha=nullable("string", pattern="^[0-9a-f]{7,40}$"), version=nullable("string", pattern="^b[0-9]+$"),
    os={"enum": ["windows", "linux", "macos", "other"]}, backend={"enum": ["cuda", "vulkan", "metal"]},
    gpu=nullable("string"), driver=nullable("string"), ram_gib=GIB, vram_gib=GIB, pcie=nullable("string"),
    model={"enum": [None, *(p.alias for p in cl.MODEL_PACKS)]}, quant=nullable("string"),
    manifest_sha8=nullable("string", pattern="^[0-9a-f]{8}$"), gpu_cache_gib=GIB,
    host_tier={"enum": [None, "pinned", "pageable", "off"]}, reader=nullable("string"),
    in_graph=nullable("boolean"), ctx=COUNT, decode_rows=COUNT,
    draft=closed(enabled=nullable("boolean"), rev=nullable("string"), accepted=COUNT, proposed=COUNT),
    req1_cold=PAIR, req2_warm=PAIR, prompt_set={"enum": [None, "chonk_std_v1"]},
    seed={"enum": [None, 42]}, temp={"enum": [None, 0]}, cache_prompt={"enum": [None, False]},
    errors={"type": "array", "items": {"enum": ["gpu_unavailable", "bench_incomplete", "snapshot_unavailable"]}},
    credit={"type": "string", "pattern": "^(@[A-Za-z0-9_][A-Za-z0-9_-]{0,38}|anonymous)$"},
    ugc_opt_in={"type": "boolean"}, sig={"type": "string", "pattern": "^[a-f0-9]{8}$"})
SCHEMA["allOf"] = [
    {"if": {"properties": {"credit": {"const": "anonymous"}}},
     "then": {"properties": {"ugc_opt_in": {"const": False}}},
     "else": {"properties": {"ugc_opt_in": {"const": True}}}},
    {"if": {"properties": {"mode": {"const": "bench"},
                           "errors": {"not": {"contains": {"const": "bench_incomplete"}}}}},
     "then": {"properties": {"req1_cold": ROW, "req2_warm": ROW, "prompt_set": {"const": "chonk_std_v1"}}},
     "else": {"properties": {"req1_cold": {"type": "null"}, "req2_warm": {"type": "null"}}}},
]
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = Draft202012Validator(SCHEMA)
PRIVATE = ("AliciaTest", "labhost72", "192.168.2.33", "fd00::17", "01:02:03:04:05:06",
           "GPU-secretnum", "nvme-12345", "hf_private", "private_prompt", "private_answer",
           r"C:\Users", "/home/", "/Users/", r"\\private", "/mnt/", "private_email@example.org")
LEAK = " ".join(PRIVATE)
BENCH = ["--bench", "ling33", "--ctx", "8192"]


@pytest.fixture(autouse=True)
def rig(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("USER", "USERNAME", "COMPUTERNAME", "HOSTNAME", "HF_TOKEN", "CHONK_SECRET",
                "GGML_TRACE", "VK_ICD_FILENAMES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(key, LEAK)
    monkeypatch.setattr(cl, "_probe", lambda cmd: "NVIDIA GeForce RTX 4090, 24576, 570.124")
    monkeypatch.setattr(cl, "_share_ram", lambda: 128.0)
    monkeypatch.setattr(cl, "_share_copy", lambda text: pytest.fail("unexpected clipboard"))
    monkeypatch.setattr(cl.http.client, "HTTPConnection", lambda *a, **k: pytest.fail("unexpected HTTP"))
    monkeypatch.setattr(cl, "_hub_listing", lambda *a, **k: pytest.fail("unexpected hub"))


@pytest.fixture
def session(monkeypatch):
    props = dict(build_info="b123-3f09e75", model_alias=LEAK, total_slots=1, chat_template=LEAK,
                 model_path=r"C:\Users\AliciaTest\Ling-3.3-flash-IQ2_XS-Q6p-00001-of-00014.gguf",
                 default_generation_settings=dict(n_ctx=8192, user=LEAK))
    stats = dict(object="chonk.stats", version=1, sleeping=False, hostname=LEAK,
                 moe_cache=dict(cache_mib=8192, host_tier=True, host_tier_pinned=True, reader=LEAK),
                 waves=dict(prompts=0, generating=0, prefill_rows=0), decode=dict(rows=0))
    rows = [dict(content=LEAK, timings=dict(prompt_n=16, predicted_n=100, cache_n=0, raw=LEAK,
                 prompt_per_second=80, predicted_per_second=rate, draft_n=10, draft_n_accepted=5))
            for rate in (12, 22)]
    calls = []

    def send(port, path, payload=None):
        calls.append((port, path, payload))
        if path == "/completion":
            return rows.pop(0)
        return {"/props": props, "/chonk_stats": stats}[path]

    monkeypatch.setattr(cl, "_share_http", send)
    stamps = iter([20, 30, 34, 39])
    monkeypatch.setattr(cl, "time", type("Clock", (), {"perf_counter": lambda: next(stamps)}))
    return props, stats, rows, calls


def check(text):
    assert all(secret not in text for secret in PRIVATE)
    r = json.loads(text, parse_constant=lambda x: pytest.fail(x))
    VALIDATOR.validate(r)
    data = {k: v for k, v in r.items() if k != "sig"}
    assert r["sig"] == hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:8]
    return r


def run(capsys, *args, status=0):
    assert cl.main(["doctor", "--share", "--json", *args]) == status
    out, err = capsys.readouterr()
    assert not err and len(out.splitlines()) == 1
    assert not list(Path.cwd().glob("*.json"))
    return check(out)


def test_default_and_installer_order(capsys):
    r = run(capsys)
    assert r == run(capsys, "--no-bench")
    assert r["gpu"] == "RTX 4090" and r["vram_gib"] == 24 and r["driver"] == "570.124"
    assert r["credit"] == "anonymous" and not r["ugc_opt_in"]
    assert cl.main(["--bin-dir", LEAK, "--backend", "cuda", "--os", "windows",
                    "doctor", "--share", "--json"]) == 0
    assert check(capsys.readouterr().out) == r


@pytest.mark.parametrize("gpu", ["RTX PRO 6000 Blackwell Workstation Edition", "A100-SXM4-80GB", "H100 80GB HBM3"])
def test_cuda_model_names(gpu, monkeypatch, capsys):
    monkeypatch.setattr(cl, "_probe", lambda cmd: f"NVIDIA {gpu}, 81920, 570.124")
    assert run(capsys)["gpu"] == gpu
    monkeypatch.setattr(cl, "_probe", lambda cmd: f"NVIDIA {gpu} labhost72, 81920, 570.124")
    assert run(capsys)["gpu"] is None


@pytest.mark.parametrize("line", [LEAK, "NVIDIA GeForce RTX 4090, 24576, " + LEAK,
                                  "labhost72, 24576, 570.124", "RTX 4090, 24576, 192.168.2.33", None])
def test_malformed_gpu_never_echoed(line, monkeypatch, capsys):
    monkeypatch.setattr(cl, "_probe", lambda cmd: line)
    r = run(capsys)
    assert r["gpu"] is r["driver"] is None and r["errors"] == ["gpu_unavailable"]


@pytest.mark.parametrize("backend,raw,gpu", [("metal", "Apple M4 Max", "Apple M4 Max"),
                                            ("vulkan", LEAK + "\ndeviceName = AMD Radeon RX 7900 XTX", "Radeon RX 7900 XTX")])
def test_other_probes(backend, raw, gpu, monkeypatch, capsys):
    monkeypatch.setattr(cl, "_probe", lambda cmd: raw)
    assert run(capsys, "--backend", backend)["gpu"] == gpu


def test_snapshot_is_read_only(session, capsys):
    props, stats, _, calls = session
    stats["decode"]["rows"] = 111
    stats["moe_cache"]["cache_mib"] = 0.0
    props.update(model_path="/home/AliciaTest/unknown.gguf", build_info=LEAK)
    r = run(capsys, "--from-last")
    assert r["model"] is r["build_sha"] is None and r["decode_rows"] == 111
    assert [c[1] for c in calls] == ["/props", "/chonk_stats"]


def test_pair(session, capsys):
    r = run(capsys, *BENCH, "--credit", "@tester")
    assert r["ugc_opt_in"] and r["credit"] == "@tester"
    assert (r["model"], r["quant"], r["build_sha"]) == ("ling33", "IQ2_XS-Q6p", "3f09e75")
    assert r["host_tier"] == "pinned" and r["gpu_cache_gib"] == 8
    assert r["draft"]["accepted"] == 10 and r["draft"]["proposed"] == 20
    for key, expected in (("req1_cold", (80, 12, 10)), ("req2_warm", (80, 22, 20))):
        assert tuple(r[key][k] for k in ("prefill_tps", "decode_tps", "wall_tps")) == expected
    payloads = [payload for _, path, payload in session[3] if path == "/completion"]
    assert len(payloads) == len({p["prompt"] for p in payloads}) == 2
    assert all(p["seed"] == 42 and p["temperature"] == 0 and p["cache_prompt"] is False for p in payloads)


def test_markdown_all_sinks(session, monkeypatch, capsys):
    copied = []
    monkeypatch.setattr(cl, "_share_copy", lambda text: copied.append(text) or True)
    session[0]["model_path"] = "/mnt/AliciaTest/Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf"
    assert cl.main(["doctor", "--share", "--bench", "hy41"]) == 0
    out, err = capsys.readouterr()
    assert not err and copied == [out.rstrip()] and len(out) <= 2000
    assert all(secret not in out for secret in PRIVATE)
    footer = out.split("```chonk-receipt\n")[1].splitlines()[0]
    saved, = Path.cwd().glob("chonk_receipt_*Z.json")
    assert saved.read_text().strip() == footer
    assert check(footer)["model"] == "hy41flash"


@pytest.mark.parametrize("args", [["--credit", LEAK], ["--credit", "@everyone"], ["--credit", "@here"],
                                  ["--credit", "@a\n```"], ["--bench", LEAK], ["--bench", "ling33", "--from-last"],
                                  ["--port", LEAK], ["--host", "labhost72"], ["--ctx", "42"]])
def test_private_errors(args, capsys):
    with pytest.raises(SystemExit) as exc:
        cl.main(["doctor", "--share", *args])
    out, err = capsys.readouterr()
    assert exc.value.code == 2 and not out and err == "Invalid receipt options. Try chonk doctor --share --help\n"


@pytest.mark.parametrize("case", ["busy", "prior", "wrong_model", "wrong_ctx", "multislot"])
def test_refuses_unmatched_server(case, session, capsys):
    props, stats, _, calls = session
    if case == "busy":
        stats["waves"]["generating"] = 1
    if case == "prior":
        stats["decode"]["rows"] = 20
    if case == "wrong_model":
        props["model_path"] = LEAK
    if case == "wrong_ctx":
        props["default_generation_settings"]["n_ctx"] = 4096
    if case == "multislot":
        props["total_slots"] = 4
    assert run(capsys, *BENCH, status=1)["errors"] == ["bench_incomplete"]
    assert len(calls) == 2


@pytest.mark.parametrize("key,bad", [("cache_n", 1), ("predicted_n", True), ("predicted_n", 0),
                                     ("prompt_per_second", float("inf")), ("predicted_per_second", float("nan")),
                                     ("draft_n_accepted", 15), ("predicted_per_second", LEAK)])
def test_second_request_fails_closed(key, bad, session, capsys):
    session[2][1]["timings"][key] = bad
    r = run(capsys, *BENCH, status=1)
    assert r["req1_cold"] is r["req2_warm"] is None


def test_schema_negative(capsys):
    r = run(capsys)
    for change in (dict(host=LEAK), dict(schema="v0"), dict(ugc_opt_in=True), dict(mode="bench"), dict(ram_gib=LEAK)):
        with pytest.raises(ValidationError):
            VALIDATOR.validate(r | change)


def test_http_rejects_redirect_and_hides_errors(monkeypatch, capsys):
    class Redirect:
        status = 302

        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 8888

        def request(self, method, path, body, headers):
            assert method == "GET" and path == "/props"

        def getresponse(self):
            return self

        def close(self):
            pass

    monkeypatch.setattr(cl.http.client, "HTTPConnection", Redirect)
    assert run(capsys, "--from-last", "--port", "8888", status=1)["errors"] == ["snapshot_unavailable"]


def test_zero_added_python_comments():
    src = (ROOT / "chonk_launch.py").read_text(encoding="utf8")
    added = src[src.index("class _ShareParser("):src.index("    args = parse_args(argv)", src.index("def main("))]
    for block in (added, Path(__file__).read_text(encoding="utf8")):
        assert not [t for t in tokenize.generate_tokens(io.StringIO(block).readline) if t.type == tokenize.COMMENT]



def test_no_side_effects(capsys):
    assert cl.main(["doctor", "--share", "--no-save", "--no-copy"]) == 0
    assert "Hardware Receipt" in capsys.readouterr().out
    assert not list(Path.cwd().glob("*.json"))


def test_file_and_clipboard_unavailable(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise PermissionError(LEAK)

    monkeypatch.setattr(cl, "open", fail, raising=False)
    monkeypatch.setattr(cl, "_share_copy", lambda text: False)
    assert cl.main(["doctor", "--share"]) == 0
    out, err = capsys.readouterr()
    assert all(secret not in out + err for secret in PRIVATE)
    assert "Receipt file unavailable" in err and "Clipboard unavailable" in err


def test_private_exception(monkeypatch, capsys):
    def fail(*args):
        raise OSError(LEAK)

    monkeypatch.setattr(cl, "_share_http", fail)
    assert run(capsys, *BENCH, status=1)["errors"] == ["bench_incomplete"]


def test_truncation_rejected(session, capsys):
    session[2][0]["truncated"] = True
    assert run(capsys, *BENCH, status=1)["errors"] == ["bench_incomplete"]
    assert len(session[3]) == 3


@pytest.mark.parametrize("sku", ["IQ2_XS", "IQ2_M", "MXFP4", "NVFP4"])
def test_share_recognizes_run_quant(session, capsys, sku):
    args = cl.parse_args(["run", "ling-3.3:" + sku, "--dry-run", "--force-draft"])
    hub = cl.resolve_hub_model(args.hub_spec, args, offline=True)
    assert hub.draft.revision == "6c9c4f97d8e694b4e2470ede1541695f27a9a2b3"
    assert hub.draft.size == 3806780960
    assert hub.draft.sha256 == "ec30e87346260e0c7ee26fd95eae20da6370d46346a68fcaf075c447b8ec7230"
    assert cl._share_model(hub.draft.name) == (None, None)
    session[0]["model_path"] = "/home/AliciaTest/" + hub.files[0].name
    receipt = run(capsys, "--bench", "ling-3.3")
    assert receipt["model"] == "ling33"
    assert receipt["quant"] == ("IQ2_XS-Q6p" if sku == "IQ2_XS" else sku)
