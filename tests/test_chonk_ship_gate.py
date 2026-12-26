import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import chonk_aba_harness as aba
from scripts import chonk_ship_gate as gate
from test_aba_harness import receipt
from test_kld_gate import report


KEY = b"synthetic-fixture-key"
ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"


def seal(v1, body):
    v1.pop("receipt_sha256", None)
    v1["receipt_sha256"] = gate.sha256(v1)
    return gate.sign_envelope(v1, body, KEY)


def evidence(gain=1.04, strata_tps=120):
    run = receipt({"cold_novel": gain})
    run.update(mode="S", binary_sha256="b" * 64, prompt_set_sha256="d" * 64, baseline_head="e" * 40)
    for name, blocks in run["buckets"].items():
        for i, block in enumerate(blocks):
            block.update(pair_id=f"{name}-{i}")
            if name == "cold_novel":
                block["strata_tps"] = strata_tps
    run["np8"] = [dict(pair_id=str(i), A=dict(completed=8, errors=0, agg_tps=100, p95=100),
                       B=dict(completed=8, errors=0, agg_tps=102, p95=98)) for i in range(5)]
    audit = aba.evaluate_run(run)
    run["L"] = {k: s["L"] for k, s in audit["buckets"].items()}
    identity = dict(git_head="f" * 40, run_id="run001", ship_matrix_cell="cell1", gpu_uuid="GPU-1",
                    binary_sha256=run["binary_sha256"], prompt_set_sha256=run["prompt_set_sha256"],
                    build_recipe_sha256="1" * 64, gate_script_sha256="2" * 64, model_sha256="a" * 64,
                    env_sha256=audit["env_sha256"]["B"], raw_artifacts_sha256="3" * 64)
    v1 = dict(identity, schema="fleet-ship-gate-v1", lane="chonk.cpp", verdict="PASS", sku="standard",
              git_dirty=False, lease_job_verified=True, i2_violations=0, frontier_claim=False,
              g1_parity=dict(required=512, ref_cold=512, cold_warm=512, short_warm_idx0=True),
              g2_kld=dict(corpus_chunks=16, unweighted_mean=0.004, ceiling=0.01),
              g3_np8=dict(completed=8, errors=0, agg_toks_lcb95=1.02, p95_lat_ucb95=0.98),
              g4_borrow=dict(effective_on=True, bytes_used=2048, hits=2, split_skips=0),
              g5_delta=dict(baseline_head=run["baseline_head"], pairs=5, e2e_lcb95=gain,
                            strata_v0236_gap_pct=100 * (1 - 100 * gain / strata_tps)),
              bench_hygiene=dict(decode_bucket="cold_novel", baseline_bucket="cold_novel",
                                 buckets_blended=False, prompt_cache_cleared=True, copy_span_inflation=False,
                                 matched_baseline=True, quant="Q8_0", prefill_tps=500, decode_tps=100 * gain,
                                 cold_novel_geomean=100 * gain))
    manifest = gate.MANIFEST.read_bytes()
    inventory = json.loads(manifest)
    slot = inventory["slots"][-1]
    t0 = dict(slot=slot["slot"], manifest_sha256=hashlib.sha256(manifest).hexdigest(), hygiene_passed=True,
              added=slot["running_added_count"], upstream=len(inventory["upstream_allowlist"]),
              required_ctests=inventory["required_ctests"],
              build_targets=inventory["build_targets"],
              mutation=dict(passed=True, valid=40, killed=34, survived=6,
                            critical_valid=4, critical_killed=4, uncovered=[]))
    t2 = [dict(suite=s, exit_code=0, verdict="PASS", skipped=False, gpu_uuid="GPU-1",
               binary_sha256=run["binary_sha256"]) for s in sorted(gate.SUITES)]
    t4 = report()
    for k in ("model_sha256", "binary_sha256", "prompt_set_sha256"):
        t4[k] = v1[k]
    return v1, dict(identity, borrow_expected=True, require_sm120=False, t0=t0, t2=t2, t3=run, t4=t4)


def verify(v1, body, reason=None):
    signed = seal(v1, body)
    result = gate.verify_envelope(v1, signed, KEY)
    if reason:
        assert result["verdict"] == "FAIL" and reason in result["reasons"][0], result
    else:
        assert result["verdict"] == "PASS", result
    return signed


def test_signed_envelope_and_tampering():
    v1, body = evidence()
    v2 = verify(v1, body)
    assert v2["schema"] == "fleet-ship-gate-v2"
    assert gate.canonical({"z": 0, "a": "\u03bb"}) == b'{"a":"\\u03bb","z":0}'
    assert v2["v1_sha256"] == hashlib.sha256(gate.canonical(v1)).hexdigest()
    unsigned = dict(v2)
    mac = unsigned.pop("hmac_sha256")
    assert hmac.digest(KEY, gate.canonical(unsigned), "sha256").hex() == mac
    for bad in (unsigned, dict(v2, hmac_sha256="f" * 64), dict(v2, borrow_expected=False)):
        assert gate.verify_envelope(v1, bad, KEY)["verdict"] == "FAIL"
    for key in (b"", b"wrong"):
        assert gate.verify_envelope(v1, v2, key)["verdict"] == "FAIL"
    assert gate.verify_envelope(v1, v2, KEY, "0" * 64)["reasons"] == ["STALE_BINARY"]
    v1["run_id"] = "tampered"
    assert gate.verify_envelope(v1, v2, KEY)["reasons"] == ["V1_BINDING"]
    rebound = gate.sign_envelope(v1, dict(body, run_id="tampered"), KEY)
    assert gate.verify_envelope(v1, rebound, KEY)["reasons"] == ["V1_RECEIPT_DIGEST"]


@pytest.mark.parametrize("section,field,value,reason", [
    ("g1_parity", "short_warm_idx0", None, "short_warm_idx0"),
    ("g1_parity", "cold_warm", 511, "PARITY"),
    ("g1_parity", "ref_cold", 511, "PARITY"),
    ("g2_kld", "ceiling", 0.05, "V1_KLD"),
    ("g3_np8", "completed", 7, "NP8"),
    ("g3_np8", "errors", 1, "NP8"),
    ("g3_np8", "agg_toks_lcb95", 0.99, "NP8"),
    ("g3_np8", "p95_lat_ucb95", 1.01, "NP8"),
    ("g4_borrow", "bytes_used", 0, "BORROW"),
    ("g4_borrow", "hits", 0, "BORROW"),
    ("g4_borrow", "split_skips", 1, "BORROW"),
    ("g5_delta", "pairs", 6, "T3_COLD"),
    ("g5_delta", "e2e_lcb95", 1.2, "T3_E2E"),
    ("g5_delta", "strata_v0236_gap_pct", 0, "STRATA_GAP"),
    ("bench_hygiene", "buckets_blended", True, "BENCH_HYGIENE"),
    ("bench_hygiene", "baseline_bucket", "warm_novel", "BENCH_HYGIENE"),
])
def test_resigned_bad_v1(section, field, value, reason):
    v1, body = evidence()
    if value is None:
        del v1[section][field]
    else:
        v1[section][field] = value
    verify(v1, body, reason)


@pytest.mark.parametrize("field,value,reason", [
    ("git_dirty", True, "GIT_HEAD"), ("lease_job_verified", False, "LEASE"),
    ("i2_violations", 1, "LEASE"), ("git_head", "bad", "digest"), ("model_sha256", "bad", "digest"),
])
def test_identity(field, value, reason):
    v1, body = evidence()
    v1[field] = value
    if field in body:
        body[field] = value
    verify(v1, body, reason)


def test_np8_raw_pairs():
    v1, body = evidence()
    pairs = body["t3"]["np8"]
    for pair in pairs:
        pair["B"]["p95"] = 99
    verify(v1, body, "NP8_FORGED_U")
    for pair in pairs:
        pair["B"]["agg_tps"] = 101
    verify(v1, body, "NP8_FORGED_L")
    pairs[0]["B"]["errors"] = 1
    verify(v1, body, "NP8_CELL")


def test_no_borrow_control():
    v1, body = evidence()
    body["borrow_expected"] = False
    verify(v1, body, "BORROW")
    v1["g4_borrow"].update(effective_on=False, hits=0, bytes_used=0)
    verify(v1, body)
    body["borrow_expected"] = True
    verify(v1, body, "BORROW")


def test_frontier():
    v1, body = evidence()
    v1["frontier_claim"] = True
    verify(v1, body, "FRONTIER")
    v1["g5_delta"]["strata_gap_closed"] = True
    verify(v1, body, "UNVERIFIED_CLOSURE")
    for gain, strata in ((1.11, 120), (1.04, 100)):
        v1, body = evidence(gain, strata)
        v1["frontier_claim"] = True
        v1["g5_delta"]["strata_gap_closed"] = strata == 100
        verify(v1, body)


@pytest.mark.parametrize("change,reason", [
    ({"slot": "07"}, "T0_HYGIENE"),
    ({"added": 188}, "T0_COUNTS"), ({"manifest_sha256": "0" * 64}, "STALE_MANIFEST"),
    ({"hygiene_passed": False}, "T0_HYGIENE"), ({"required_ctests": []}, "T0_INVENTORY"),
])
def test_manifest(change, reason):
    v1, body = evidence()
    body["t0"].update(change)
    verify(v1, body, reason)


def test_bad_mutations():
    v1, body = evidence()
    body["t0"]["mutation"].update(killed=33, survived=7)
    verify(v1, body, "T0_MUTATION")
    body["t0"]["mutation"].update(killed=34, survived=6, critical_killed=3)
    verify(v1, body, "T0_MUTATION")


@pytest.mark.parametrize("change", [
    {"exit_code": 77}, {"exit_code": False}, {"skipped": True}, {"verdict": "HOLD"},
    {"binary_sha256": "1" * 64}, {"gpu_uuid": "GPU-2"},
])
def test_cuda_required(change):
    v1, body = evidence()
    body["t2"][0].update(change)
    verify(v1, body, "CUDA_PARITY")


def test_cuda_inventory():
    v1, body = evidence()
    body["require_sm120"] = True
    verify(v1, body, "CUDA_INVENTORY")
    body["t2"].append(dict(body["t2"][0], suite="mxfp8"))
    verify(v1, body)
    body["t2"].append(body["t2"][0])
    verify(v1, body, "DUPLICATE_ID")


def test_raw_pair_audit():
    v1, body = evidence()
    run = body["t3"]
    run["L"]["cold_novel"] = v1["g5_delta"]["e2e_lcb95"] = 1.15
    verify(v1, body, "T3_FORGED_L")
    blocks = run["buckets"]["cold_novel"]
    for block in blocks:
        block["B"]["tps"] = 99
    verify(v1, body, "LOWER_BOUND_FAIL")
    blocks[0] = blocks[1]
    verify(v1, body, "DUPLICATE_ID")
    del run["buckets"]["pp32k"]
    verify(v1, body, "T3_INVENTORY")


def test_t4_binding():
    v1, body = evidence()
    v1["g2_kld"]["unweighted_mean"] = 0
    verify(v1, body, "T4_MEAN")
    body["t4"]["live_state"]["candidate"]["conv"] = "a" * 64
    verify(v1, body, "LIVE_STATE_MISMATCH")
    body["t4"]["binary_sha256"] = "f" * 64
    verify(v1, body, "T4_IDENTITY")


def test_cli(tmp_path):
    v1, body = evidence()
    v2 = seal(v1, body)
    a, b = tmp_path / "v1.json", tmp_path / "v2.json"
    a.write_bytes(gate.canonical(v1))
    b.write_bytes(gate.canonical(v2))
    command = [sys.executable, gate.__file__, "--v1", a, "--v2", b, "--json",
               "--hmac-key-env", "CHONK_TEST_KEY", "--expected-binary-sha", v1["binary_sha256"]]
    env = dict(os.environ, CHONK_TEST_KEY=KEY.decode())
    assert json.loads(subprocess.check_output(command, env=env))["verdict"] == "PASS"
    for bad in (dict(env, CHONK_TEST_KEY=""), dict(env, CHONK_TEST_KEY="other")):
        proc = subprocess.run(command, env=bad, capture_output=True)
        assert proc.returncode == 1 and json.loads(proc.stdout)["verdict"] == "FAIL"
    b.write_bytes(b'{"schema":"duplicate",' + b.read_bytes()[1:])
    proc = subprocess.run(command, env=env, capture_output=True)
    assert proc.returncode == 1 and json.loads(proc.stdout)["reasons"] == ["DUPLICATE_JSON_KEY"]


def test_manual_cuda_workflow():
    text = (WORKFLOWS / "ci-self-hosted-cuda.yml").read_text(encoding="ascii")
    workflow = yaml.safe_load(text)
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert "pull_request" not in text and "push" not in text
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"ref", "cuda_archs", "require_sm120"}
    assert inputs["require_sm120"]["type"] == "boolean" and inputs["require_sm120"]["default"] is False
    job = workflow["jobs"]["cuda"]
    assert job["runs-on"] == ["self-hosted", "linux", "x64", "cuda"]
    assert job["env"]["LLAMA_CPP_BASE_SHA"] == "5090ef2882aa8c665218b633b840ef48afd186c0"
    assert not job.get("continue-on-error") and all(not s.get("continue-on-error") for s in job["steps"])
    assert "--whitespace=error" in text and "patches/chonk-v2.4.patch" in text
    suites = re.findall(r"test-chonk-cuda --only (.+)$", text, re.M)
    assert sorted(suites) == sorted(gate.SUITES | {"mxfp8"})
    assert 'if [[ "$REQUIRE_SM120" == true ]]; then\n            llama_build/bin/test-chonk-cuda --only mxfp8' in text
    assert job["steps"][-1]["run"].startswith("set -euo pipefail")


@pytest.mark.parametrize("name", ["ci-self-hosted-cuda.yml", "ci-preflight.yml"])
def test_bash_syntax(name):
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = str(git_bash) if os.name == "nt" and git_bash.exists() else shutil.which("bash")
    assert bash
    workflow = yaml.safe_load((WORKFLOWS / name).read_text(encoding="ascii"))
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "run" in step and step.get("shell", "bash") == "bash":
                subprocess.run([bash, "-n"], input=step["run"].encode("ascii"), check=True)
