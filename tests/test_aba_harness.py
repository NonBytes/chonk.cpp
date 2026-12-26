import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import chonk_aba_harness as harness


ROOT = Path(__file__).resolve().parents[1]
WIN = dict(cold_novel=1.04, warm_novel=1.005, iterative_edit=1.005, pp32k=1.005)


def arm(key):
    return dict(env={"CHONK_PIN_BUDGET_GIB": "16", "CHONK_TEST": key, "OTHER": "same"},
                gpu_uuid="GPU-1", clocks={"core": 1800, "memory": 9500}, threads=8,
                model_sha256="a" * 64, draft_sha256="none", context=65536, moe_cache_mib=8192,
                kv="F16", seed=42, temp=0, speculative=False)


def cell(ratio, index):
    return dict(tps=100 * ratio, p95=0.012, p99=0.016, sha256=f"{index:064x}",
                emitted_tokens=128, committed_output=128,
                vram_bytes=1_000_000_000, h2d_bytes=20_000_000, nvme_bytes=0,
                direct_io_failed=False, fallback_errors=0, logs="", will_spill_nvme=False,
                unknown_phase_events=0, lookups=30, hits=20, vram_miss_h2d_host=4,
                vram_miss_h2d_carry=3, vram_miss_nvme=2, cpu_misses=1,
                min_host_avail_bytes=10 << 30, min_host_remain_bytes=6 << 30,
                os_floor_bytes=4 << 30, min_axis_slack_bytes=2 << 30, cycle_pin_broken=0)


def receipt(gains=None, n=5):
    buckets = {}
    for name in WIN:
        ratio = (gains or {}).get(name, 1)
        buckets[name] = [dict(order=order, A=cell(1, i), B=cell(ratio, i))
                         for i, order in enumerate(harness.paired_orders(n))]
    return dict(arms={"A": arm("0"), "B": arm("1")}, flag="CHONK_TEST", factor_keys=["CHONK_TEST"], buckets=buckets,
                runner=dict(os_floor_bytes=4 << 30, bw_vram_bps=1_000_000_000_000, bw_h2d_bps=20_000_000_000,
                            bw_nvme_bps=5_000_000_000))


def candidate(run):
    return run["buckets"]["cold_novel"][0]["B"]


def reject(run, reason, mode="R"):
    result = harness.evaluate_run(run, mode)
    assert result["verdict"] == "FAIL", result
    assert reason in result["reasons"], result
    return result


def test_control_and_win():
    control = receipt()
    result = harness.evaluate_run(control)
    assert result["verdict"] == "PASS"
    assert all(b["L"] == 1 and b["s_r"] == 0 and b["n_req"] == 5 for b in result["buckets"].values())
    reject(control, "LOWER_BOUND_FAIL", "S")
    win = harness.evaluate_run(receipt(WIN), "S")
    assert win["verdict"] == "PASS"
    assert {key: b["L"] for key, b in win["buckets"].items()} == pytest.approx(WIN)


def test_paired_bootstrap_student_and_power():
    ratios = [1.04, 1.05, 1.03, 1.04, 1.04]
    stats = harness.paired_stats(ratios)
    assert stats == harness.paired_stats(ratios)
    assert stats["bca"] == pytest.approx(1.0359692446956954)
    assert stats["student"] == stats["L"] == pytest.approx(1.0332609511607391)
    assert harness.t_095(8) == pytest.approx(1.8595480375)
    run = receipt(WIN)
    for block, deviation in zip(run["buckets"]["cold_novel"], [-0.018, 0.018, 0, -0.018, 0.018]):
        block["B"]["tps"] *= math.exp(deviation)
    stats = reject(run, "BENCH_HIGH_JITTER", "S")["buckets"]["cold_novel"]
    assert stats["s_r"] == pytest.approx(0.018)
    assert stats["n_req"] == 7


def test_bootstrap_vetoes_student_only_win():
    run = receipt(dict(WIN, cold_novel=1.026), n=9)
    candidate(run)["tps"] = 100
    stats = reject(run, "LOWER_BOUND_FAIL", "S")["buckets"]["cold_novel"]
    assert stats["L"] == stats["bca"] < 1.015 < stats["student"]


def test_latency_uses_inverse_ratio():
    run = receipt(WIN)
    for block in run["buckets"]["pp32k"]:
        block["metric"] = "latency"
        for key in "AB":
            block[key]["t_meas"] = 1 / block[key].pop("tps")
    result = harness.evaluate_run(run, "S")
    assert result["verdict"] == "PASS"
    assert result["buckets"]["pp32k"]["L"] == pytest.approx(1.005)


def test_order_and_canonical_factors():
    run = receipt(n=6)
    assert sorted(harness.paired_orders(6)) == ["AB"] * 3 + ["BA"] * 3
    assert harness.paired_orders(6) == harness.paired_orders(6)
    b = run["arms"]["B"]
    b["env"] = dict(reversed(b["env"].items()))
    b["clocks"] = dict(reversed(b["clocks"].items()))
    result = harness.evaluate_run(run)
    assert result["verdict"] == "PASS"
    assert result["env_sha256"]["A"] == result["env_sha256"]["B"]
    b["env"]["OTHER"] = "changed"
    reject(run, "HARNESS_ENV_MISMATCH")
    b["env"]["OTHER"] = "same"
    for block in run["buckets"]["warm_novel"]:
        block["order"] = "AB"
    reject(run, "UNBALANCED_ORDER")


@pytest.mark.parametrize("keys", [[], ["OTHER"], ["CHONK_TEST", "OTHER"], ["CHONK_TEST"] * 2, "CHONK_TEST"])
def test_exact_factor_keys(keys):
    run = receipt()
    run["factor_keys"] = keys
    reject(run, "HARNESS_ENV_MISMATCH")


def test_factor_must_match_declared_flag():
    run = receipt()
    run["flag"] = "OTHER"
    reject(run, "HARNESS_ENV_MISMATCH")


@pytest.mark.parametrize("a,b", [("0", "0"), ("1", "1"), ("1", "0"), ("0", "2"), ("off", "on"), (0, 1)])
def test_strict_treatment_levels(a, b):
    run = receipt()
    run["arms"]["A"]["env"]["CHONK_TEST"] = a
    run["arms"]["B"]["env"]["CHONK_TEST"] = b
    reject(run, "HARNESS_ENV_MISMATCH")


@pytest.mark.parametrize("floor", [0, -1])
def test_positive_configured_floor(floor):
    run = receipt()
    run["runner"]["os_floor_bytes"] = floor
    for blocks in run["buckets"].values():
        for block in blocks:
            for arm_name in "AB":
                block[arm_name]["os_floor_bytes"] = floor
    assert harness.evaluate_run(run)["verdict"] != "PASS"


def test_cell_cannot_lower_configured_floor():
    run = receipt()
    candidate(run).update(os_floor_bytes=1, min_host_avail_bytes=2)
    reject(run, "HOST_FLOOR_BREACH")


@pytest.mark.parametrize("key", ["min_host_remain_bytes", "min_axis_slack_bytes"])
def test_signed_slack(key):
    run = receipt()
    run["buckets"]["pp32k"][-1]["A"][key] = -1
    reject(run, "HOST_FLOOR_BREACH")


@pytest.mark.parametrize("slack", [True, 0.0, "0", (1 << 64) - 1])
def test_invalid_axis_slack(slack):
    run = receipt()
    candidate(run)["min_axis_slack_bytes"] = slack
    assert harness.evaluate_run(run)["verdict"] != "PASS"


@pytest.mark.parametrize("name,value", [
    ("CHONK_PIN_BUDGET_GIB", "12"), ("moe_cache_mib", 4096), ("model_sha256", "c" * 64),
    ("draft_sha256", "c" * 64), ("context", 2048), ("gpu_uuid", "GPU-2"),
    ("clocks", {"core": 2000}), ("threads", 16), ("kv", "Q8"), ("seed", 1), ("temp", 0.5),
])
def test_factor_cannot_hide_environment_change(name, value):
    run = receipt()
    run["factor_keys"].append(name)
    b = run["arms"]["B"]
    (b["env"] if name in b["env"] else b)[name] = value
    reject(run, "HARNESS_ENV_MISMATCH")


@pytest.mark.parametrize("change,reason", [
    (dict(emitted_tokens=127, committed_output=127), "TOKEN_COUNT_MISMATCH"),
    (dict(committed_output=129), "TOKEN_COUNT_MISMATCH"),
    (dict(committed_output=130, documented_eos=True), "TOKEN_COUNT_MISMATCH"),
    (dict(sha256="f" * 64), "GREEDY_SHA_MISMATCH"),
    (dict(tps=2000), "ROOFLINE_IMPOSSIBLE"),
    (dict(t_meas=0.0001), "ROOFLINE_IMPOSSIBLE"),
    (dict(h2d_bytes=250_000_000), "ROOFLINE_IMPOSSIBLE"),
    (dict(nvme_bytes=60_000_000), "ROOFLINE_IMPOSSIBLE"),
    (dict(tps=460), "BENCH_HIGH_JITTER"),
    (dict(unknown_phase_events=1), "UNKNOWN_PHASE_IN_TIMED_CELL"),
    (dict(direct_io_failed=True), "DIRECT_IO_FALLBACK"),
    (dict(logs="NVMe disabled after a failed read!"), "DIRECT_IO_FALLBACK"),
    (dict(fallback_errors=1), "DIRECT_IO_FALLBACK"),
    (dict(logs=["reader", "Disabled after a failed read"]), "DIRECT_IO_FALLBACK"),
    (dict(will_spill_nvme=True, nvme_direct_bytes=0, nvme_direct_gbps=1), "DIRECT_IO_FALLBACK"),
    (dict(will_spill_nvme=True, nvme_direct_bytes=1, nvme_direct_gbps=0.49), "DIRECT_IO_FALLBACK"),
    (dict(lookups=31), "COUNTER_CONSERVATION_FAIL"),
    (dict(vram_miss_h2d_carry=4), "COUNTER_CONSERVATION_FAIL"),
    (dict(cycle_pin_broken=1), "HOST_FLOOR_BREACH"),
    (dict(min_host_avail_bytes=(4 << 30) - 1), "HOST_FLOOR_BREACH"),
    (dict(min_host_remain_bytes=-1), "HOST_FLOOR_BREACH"),
])
def test_telemetry_and_quality(change, reason):
    run = receipt()
    candidate(run).update(change)
    reject(run, reason)


def test_timing_cannot_override_throughput_and_roof():
    run = receipt()
    candidate(run).update(tps=2000, t_meas=0.01)
    result = reject(run, "INCONSISTENT_TIMING")
    assert "ROOFLINE_IMPOSSIBLE" in result["reasons"]


def test_zero_headroom_at_host_floor():
    run = receipt()
    b = candidate(run)
    b.update(min_host_avail_bytes=b["os_floor_bytes"], min_host_remain_bytes=0, min_axis_slack_bytes=0)
    assert harness.evaluate_run(run)["verdict"] == "PASS"


def test_documented_eos_and_spill_boundaries():
    run = receipt()
    candidate(run).update(committed_output=129, documented_eos=True,
                          will_spill_nvme=True, nvme_direct_bytes=128_000_000, nvme_direct_gbps=0.5,
                          nvme_bytes=1_000_000)
    assert harness.evaluate_run(run)["verdict"] == "PASS"


def test_hash_and_approved_kld():
    run = receipt(WIN)
    block = run["buckets"]["cold_novel"][0]
    for key in "AB":
        block[key]["sha16"] = block[key].pop("sha256")[:16]
    assert harness.evaluate_run(run)["verdict"] == "PASS"
    assert harness.evaluate_run(run, "S")["verdict"] == "HOLD"
    block["B"]["sha16"] = "f" * 16
    reject(run, "GREEDY_SHA_MISMATCH")
    run = receipt(WIN)
    candidate(run)["sha256"] = "f" * 64
    run["approved_kld_limit"] = 0.02
    for blocks in run["buckets"].values():
        for block in blocks:
            block["B"]["mean_kld"] = 0.01
    reject(run, "GREEDY_SHA_MISMATCH", "S")
    assert harness.evaluate_run(run, "S", approved_kld_limit=0.01)["verdict"] == "PASS"
    result = harness.evaluate_run(run, "S", approved_kld_limit=0.009)
    assert result["verdict"] == "FAIL" and "KLD_LIMIT_EXCEEDED" in result["reasons"]


@pytest.mark.parametrize("key", ["p95", "p99"])
def test_median_tail(key):
    run = receipt()
    for block in run["buckets"]["warm_novel"][:3]:
        block["B"][key] += 0.001
    reject(run, "TAIL_REGRESSION")


@pytest.mark.parametrize("mode", ["R", "S"])
def test_median_loss_inside_confidence_tolerance(mode):
    run = receipt(dict(WIN, warm_novel=0.999))
    assert reject(run, "MEDIAN_REGRESSION", mode)["reasons"] == ["MEDIAN_REGRESSION"]


@pytest.mark.parametrize("case,ratios", [
    ("DE-017", dict(cold_novel=0.926, warm_novel=0.885)),
    ("DE-018", dict(cold_novel=0.948)),
    ("DE-020", dict(cold_novel=0.35)),
    ("DE-021", dict(cold_novel=0.963, warm_novel=0.965)),
    ("DE-022", dict(iterative_edit=0.801)),
    ("PP32K", dict(pp32k=0.836)),
])
def test_historical_regressions(case, ratios):
    run = receipt(WIN | ratios)
    if case == "DE-018":
        candidate(run)["sha256"] = "f" * 64
        reject(run, "GREEDY_SHA_MISMATCH", "S")
    if case == "DE-020":
        for arm_data in run["arms"].values():
            arm_data["speculative"] = True
        candidate(run)["h2d_bytes"] *= 2
        reject(run, "SPEC_BYTE_BLOAT", "S")
    result = reject(run, "LOWER_BOUND_FAIL", "S")
    assert {name for name, b in result["buckets"].items() if b["reasons"]} == set(ratios)


@pytest.mark.parametrize("omit_flag", [False, True])
def test_draft_digest_enforces_byte_limit(omit_flag):
    run = receipt(WIN)
    candidate(run)["h2d_bytes"] *= 2
    assert harness.evaluate_run(run, "S")["verdict"] == "PASS"
    for arm_data in run["arms"].values():
        arm_data["draft_sha256"] = "abcd" * 16
        if omit_flag:
            del arm_data["speculative"]
    reject(run, "SPEC_BYTE_BLOAT", "S")


def test_speculative_cost_and_zero_baseline():
    run = receipt(WIN)
    for arm_data in run["arms"].values():
        arm_data["speculative"] = True
    b = run["buckets"]["iterative_edit"][0]["B"]
    b["nvme_bytes"] = 150_000
    assert harness.evaluate_run(run, "S")["verdict"] == "PASS"
    b["nvme_bytes"] += 1
    reject(run, "SPEC_BYTE_BLOAT", "S")
    for block in run["buckets"]["cold_novel"]:
        block["B"]["tps"] = 105
    assert harness.evaluate_run(run, "S")["verdict"] == "PASS"
    run["buckets"]["iterative_edit"][0]["A"]["h2d_bytes"] = 0
    reject(run, "SPEC_BYTE_BLOAT", "S")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -1, True, "100"])
def test_invalid_rates(bad):
    run = receipt()
    candidate(run)["tps"] = bad
    assert harness.evaluate_run(run)["verdict"] != "PASS"


@pytest.mark.parametrize("path", [
    ("factor_keys",), ("flag",), ("arms", "B", "env", "CHONK_TEST"), ("runner", "os_floor_bytes"),
    ("buckets", "cold_novel", 1, "B", "min_axis_slack_bytes"),
    ("buckets", "pp32k"), ("buckets", "warm_novel", 2), ("buckets", "iterative_edit", 0, "A"),
    ("arms", "B", "env", "CHONK_PIN_BUDGET_GIB"), ("runner", "bw_h2d_bps"),
    ("buckets", "cold_novel", 1, "B", "sha256"), ("buckets", "cold_novel", 1, "A", "vram_bytes"),
    ("buckets", "warm_novel", 3, "B", "fallback_errors"), ("buckets", "pp32k", 2, "A", "cpu_misses"),
    ("buckets", "cold_novel", 1, "order"),
    ("buckets", "cold_novel", 1, "B", "min_host_avail_bytes"),
])
def test_missing_evidence(path):
    run = receipt(WIN)
    node = run
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    assert harness.evaluate_run(run, "S")["verdict"] == "HOLD"


@pytest.mark.parametrize("gains,verdict", [(WIN, "PASS"), ({}, "FAIL"), (None, "HOLD")])
def test_cli_json_roundtrip(tmp_path, gains, verdict):
    run = receipt(gains) if gains is not None else {}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(run), encoding="ascii")
    proc = subprocess.run([sys.executable, "scripts/chonk_aba_harness.py", "--input", path, "--mode", "S",
                           "--json"], cwd=ROOT, text=True, capture_output=True)
    assert proc.returncode == int(verdict != "PASS"), proc.stderr
    assert json.loads(proc.stdout) == harness.evaluate_run(run, "S")
    assert json.loads(proc.stdout)["verdict"] == verdict
