import argparse
import hashlib
import json
import math
import random
import re
import statistics
from pathlib import Path


BUCKETS = ("cold_novel", "warm_novel", "iterative_edit", "pp32k")
CHANNELS = ("vram", "h2d", "nvme")
MISSES = ("vram_miss_h2d_host", "vram_miss_h2d_carry", "vram_miss_nvme", "cpu_misses")
LOCKED = ("model_sha256", "draft_sha256", "context", "gpu_uuid", "clocks", "threads",
          "moe_cache_mib", "kv", "seed", "temp", "CHONK_PIN_BUDGET_GIB")


def paired_orders(n, seed=42):
    rng = random.Random(seed)
    orders = ["AB", "BA"] * (n // 2)
    if n % 2:
        orders.append(rng.choice(("AB", "BA")))
    rng.shuffle(orders)
    return orders


def t_095(df):
    def integral(theta):
        s, c = math.sin(theta), math.cos(theta)
        value = theta if df % 2 else s
        for k in range(2 if df % 2 else 3, df, 2):
            value = ((k - 1) * value + s * c ** (k - 1)) / k
        return value

    lo, hi = 0.0, math.pi / 2
    target = 0.9 * integral(hi)
    for _ in range(54):
        mid = (lo + hi) / 2
        if integral(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan(mid)


def bca_lower(logs, estimate):
    n = len(logs)
    rng = random.Random(42)
    samples = sorted(math.exp(statistics.fmean(rng.choices(logs, k=n))) for _ in range(2000))
    below = sum(x < estimate for x in samples) + 0.5 * samples.count(estimate)
    normal = statistics.NormalDist()
    bias = normal.inv_cdf(max(0.5, min(1999.5, below)) / 2000)
    total = math.fsum(logs)
    jack = [math.exp((total - x) / (n - 1)) for x in logs]
    center = statistics.fmean(jack)
    delta = [center - x for x in jack]
    norm = math.hypot(*delta)
    accel = math.fsum((x / norm) ** 3 for x in delta) / 6 if norm else 0.0
    z = bias + normal.inv_cdf(0.05)
    index = 1999 * normal.cdf(bias + z / (1 - accel * z))
    return samples[int(index)] + (index % 1) * (samples[math.ceil(index)] - samples[int(index)])


def paired_stats(ratios):
    logs = [math.log(r) for r in ratios]
    n = len(logs)
    mean = statistics.fmean(logs)
    sd = statistics.stdev(logs)
    required = max(5, min(9, math.ceil((2.927 * sd / 0.02) ** 2)))
    estimate = math.exp(mean)
    student = bca = estimate
    if sd:
        student = math.exp(mean - t_095(n - 1) * sd / math.sqrt(n))
        bca = bca_lower(logs, estimate)
    return {"n": n, "s_r": sd, "n_req": required, "geomean": estimate,
            "student": student, "bca": bca, "L": min(student, bca)}


def number(value, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (positive and not value):
        raise ValueError("invalid measurement")
    return value


def count(cell, key):
    value = cell[key]
    if type(value) is not int or value < 0:
        raise ValueError(key)
    return value


def flag(cell, key):
    if type(cell[key]) is not bool:
        raise ValueError(key)
    return cell[key]


def digest(value, size=64):
    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-fA-F]{{{size}}}", value):
        raise ValueError("invalid digest")
    return value.lower()


def env_sha256(arm, treatment):
    env = arm["env"]
    for key in ("gpu_uuid", "kv", "clocks"):
        if not arm[key]:
            raise ValueError(key)
    pin = env["CHONK_PIN_BUDGET_GIB"]
    if isinstance(pin, str):
        pin = float(pin)
    number(pin)
    digest(arm["model_sha256"])
    if arm["draft_sha256"] != "none":
        digest(arm["draft_sha256"])
    for key in ("threads", "context"):
        if not count(arm, key):
            raise ValueError(key)
    count(arm, "moe_cache_mib")
    count(arm, "seed")
    number(arm["temp"])
    if "speculative" in arm or arm["draft_sha256"] == "none":
        flag(arm, "speculative")
    locked = arm.copy()
    locked["env"] = {k: v for k, v in env.items() if k != treatment}
    data = json.dumps(locked, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def token_hash(cell, mode):
    if "sha256" in cell:
        sha = digest(cell["sha256"])
        if "sha16" in cell and digest(cell["sha16"], 16) != sha[:16]:
            raise ValueError("inconsistent token digest")
        return sha
    if mode == "S":
        raise KeyError("sha256")
    return digest(cell["sha16"], 16)


def audit_cell(cell, bandwidth, latency, floor, errors):
    if latency:
        value = seconds = number(cell["t_meas"], positive=True)
    else:
        value = number(cell["tps"], positive=True)
        seconds = 1 / value
    if "t_meas" in cell and "tps" in cell:
        if not math.isclose(number(cell["t_meas"], True) * number(cell["tps"], True), 1, rel_tol=1e-6):
            errors.add("INCONSISTENT_TIMING")
        seconds = min(seconds, cell["t_meas"], 1 / cell["tps"])
    traffic = [number(cell[key + "_bytes"]) for key in CHANNELS]
    roof = max(size / bw for size, bw in zip(traffic, bandwidth))
    if seconds < 0.95 * roof:
        errors.add("ROOFLINE_IMPOSSIBLE")

    logs = cell["logs"]
    if isinstance(logs, list) and all(isinstance(line, str) for line in logs):
        logs = "\n".join(logs)
    if not isinstance(logs, str):
        raise ValueError("logs")
    failed = flag(cell, "direct_io_failed")
    fallbacks = count(cell, "fallback_errors")
    if failed or fallbacks or "disabled after a failed read" in logs.lower():
        errors.add("DIRECT_IO_FALLBACK")
    if flag(cell, "will_spill_nvme"):
        direct = count(cell, "nvme_direct_bytes")
        gbps = number(cell["nvme_direct_gbps"])
        if not direct or gbps < 0.50:
            errors.add("DIRECT_IO_FALLBACK")
    if count(cell, "unknown_phase_events"):
        errors.add("UNKNOWN_PHASE_IN_TIMED_CELL")
    if count(cell, "lookups") != count(cell, "hits") + sum(count(cell, k) for k in MISSES):
        errors.add("COUNTER_CONSERVATION_FAIL")
    emitted = count(cell, "emitted_tokens")
    difference = count(cell, "committed_output") - emitted
    if not emitted or (difference and not (abs(difference) == 1 and cell.get("documented_eos") is True)):
        errors.add("TOKEN_COUNT_MISMATCH")
    slack = [count(cell, "min_host_avail_bytes") - floor]
    for key in ("min_host_remain_bytes", "min_axis_slack_bytes"):
        value_bytes = cell[key]
        if type(value_bytes) is not int or not -(1 << 63) <= value_bytes < (1 << 63):
            raise ValueError(key)
        slack.append(value_bytes)
    if count(cell, "cycle_pin_broken") or count(cell, "os_floor_bytes") != floor or min(slack) < 0:
        errors.add("HOST_FLOOR_BREACH")
    cost = traffic[1] + bandwidth[1] / bandwidth[2] * traffic[2]
    return value, number(cost)


def audit_bucket(blocks, name, mode, bandwidth, floor, speculative, approved_kld_limit, errors):
    orders = [block["order"] for block in blocks]
    if any(o not in ("AB", "BA") for o in orders) or abs(orders.count("AB") - orders.count("BA")) > 1:
        errors.add("UNBALANCED_ORDER")
    metric = blocks[0].get("metric", "throughput")
    if metric not in ("throughput", "latency") or any(b.get("metric", "throughput") != metric for b in blocks):
        raise ValueError("mixed metrics")
    latency = metric == "latency"
    data = {"A": [], "B": []}
    ratios = []
    excess = False
    for block in blocks:
        a, b = block["A"], block["B"]
        x, cost_a = audit_cell(a, bandwidth, latency, floor, errors)
        y, cost_b = audit_cell(b, bandwidth, latency, floor, errors)
        data["A"].append(x)
        data["B"].append(y)
        ratios.append(number(x / y if latency else y / x, positive=True))
        if a["emitted_tokens"] != b["emitted_tokens"]:
            errors.add("TOKEN_COUNT_MISMATCH")
        sha_a, sha_b = token_hash(a, mode), token_hash(b, mode)
        if mode == "S" and approved_kld_limit is not None:
            if number(b["mean_kld"]) > approved_kld_limit:
                errors.add("KLD_LIMIT_EXCEEDED")
        elif sha_a != sha_b:
            errors.add("GREEDY_SHA_MISMATCH")
        if speculative and cost_b > 1.03 * cost_a:
            if not cost_a:
                errors.add("SPEC_BYTE_BLOAT")
            excess = True

    stats = paired_stats(ratios)
    if stats["s_r"] > 0.020 or stats["n"] < stats["n_req"]:
        errors.add("BENCH_HIGH_JITTER")
    threshold = 0.985 if mode == "R" else (1.015 if name == "cold_novel" else 0.990)
    if stats["L"] < threshold:
        errors.add("LOWER_BOUND_FAIL")
    ma, mb = (statistics.median(data[arm]) for arm in "AB")
    if (latency and mb > ma) or (not latency and mb < ma):
        errors.add("MEDIAN_REGRESSION")
    if mode == "R":
        for tail in ("p95", "p99"):
            ta, tb = (statistics.median(number(block[arm][tail], True) for block in blocks) for arm in "AB")
            if tb > ta:
                errors.add("TAIL_REGRESSION")
    return stats, excess


def evaluate_run(receipt, mode=None, *, approved_kld_limit=None):
    result = {"verdict": "HOLD", "buckets": {}}
    errors = set()
    where = "environment"
    try:
        mode = receipt.get("mode", "R") if mode is None else mode
        if mode not in ("R", "S"):
            raise ValueError("mode")
        result["mode"] = mode
        if approved_kld_limit is not None:
            number(approved_kld_limit)
        treatment = receipt["flag"]
        if not isinstance(treatment, str) or not treatment.strip() or treatment in LOCKED:
            raise ValueError("flag")
        arms = receipt["arms"]
        if receipt["factor_keys"] != [treatment] or [arms[k]["env"][treatment] for k in "AB"] != ["0", "1"]:
            errors.add("HARNESS_ENV_MISMATCH")
        hashes = {k: env_sha256(arms[k], treatment) for k in "AB"}
        result["env_sha256"] = hashes
        if hashes["A"] != hashes["B"]:
            errors.add("HARNESS_ENV_MISMATCH")
        floor = count(receipt["runner"], "os_floor_bytes")
        if not floor:
            raise ValueError("os_floor_bytes")
        bandwidth = [number(receipt["runner"][f"bw_{key}_bps"], True) for key in CHANNELS]
        speculative = any(arms[k]["draft_sha256"] != "none" or arms[k]["speculative"] for k in "AB")
        for where in BUCKETS:
            blocks = receipt["buckets"][where]
            if not isinstance(blocks, list) or len(blocks) < 5:
                errors.add("BENCH_HIGH_JITTER")
                raise KeyError("five paired blocks")
            issues = set()
            stats, excess = audit_bucket(blocks, where, mode, bandwidth, floor,
                                         speculative, approved_kld_limit, issues)
            result["buckets"][where] = stats
            if excess and result["buckets"]["cold_novel"]["L"] < 1.05:
                issues.add("SPEC_BYTE_BLOAT")
            stats["reasons"] = sorted(issues)
            errors.update(issues)
        result["verdict"] = "FAIL" if errors else "PASS"
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        errors.add("MISSING_EVIDENCE" if isinstance(exc, KeyError) else "INVALID_EVIDENCE")
        result["detail"] = f"{where}: {exc}"
    result["reasons"] = sorted(errors)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Audit paired benchmark receipts. See tests/test_aba_harness.py for a complete input.",
        epilog="Supply flag, factor_keys=[flag], arms A/B with env[flag] set to strings 0/1, runner "
               "bandwidths in B/s and a positive os_floor_bytes matching every cell. Include signed "
               "min_axis_slack_bytes in every cell across four buckets of paired blocks. "
               "Each block has order AB or BA and cells A and B. Use tps for throughput or set metric "
               "to latency and supply t_meas in seconds per token. Traffic is bytes per emitted token.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--mode", choices=("R", "S"), help="Override receipt mode (R refactor, S speed)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = evaluate_run(json.loads(args.input.read_text(encoding="utf-8")), args.mode)
    except (OSError, ValueError) as exc:
        result = {"verdict": "HOLD", "reasons": ["INVALID_EVIDENCE"], "detail": str(exc)}
    if args.json:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        print(result["verdict"], *result["reasons"], result.get("detail", ""))
        for name, stats in result.get("buckets", {}).items():
            print(name, f"n={stats['n']} L={stats['L']:.6f}", *stats["reasons"])
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
