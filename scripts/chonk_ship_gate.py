import argparse
import hashlib
import hmac
import json
import math
import os
import re
from pathlib import Path

if __package__:
    from . import chonk_aba_harness as aba
    from .chonk_kld_gate import INVALID, LIMITS, evaluate_kld_report, load_json, require, unique_rows
else:
    import chonk_aba_harness as aba
    from chonk_kld_gate import INVALID, LIMITS, evaluate_kld_report, load_json, require, unique_rows


SCHEMA = "fleet-ship-gate-v2"
MANIFEST = Path(__file__).with_name("chonk_delta.json")
HASHES = ("binary_sha256", "build_recipe_sha256", "gate_script_sha256", "prompt_set_sha256",
          "model_sha256", "env_sha256", "raw_artifacts_sha256")
IDENTITY = ("run_id", "git_head", "gpu_uuid", "ship_matrix_cell", *HASHES)
SUITES = {"indexer", "gdp3 exact", "gdp3 tf32", "gdp3 bf16", "lmhead2bit", "argmax",
          "mm-small-k", "ese-mmvq"}


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def sha256(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def signature(body, key):
    require(isinstance(key, bytes) and key, "MISSING_HMAC_KEY")
    return hmac.new(key, canonical(body), hashlib.sha256).hexdigest()


def sign_envelope(v1, evidence, key):
    body = {k: v for k, v in evidence.items() if k != "hmac_sha256"}
    body.update(schema=SCHEMA, v1_sha256=sha256(v1))
    return dict(body, hmac_sha256=signature(body, key))


def same(value, expected, reason):
    require(math.isclose(aba.number(value), expected, rel_tol=1e-12, abs_tol=1e-15), reason)


def check_v1(v1, borrow_expected, expected_binary_sha):
    require(v1["schema"] == "fleet-ship-gate-v1" and v1["verdict"] == "PASS"
            and v1["lane"] == "chonk.cpp", "V1_SCHEMA")
    body = {k: v for k, v in v1.items() if k not in ("receipt_sha256", "receipt_hmac_sha256")}
    require(sha256(body) == v1["receipt_sha256"], "V1_RECEIPT_DIGEST")
    for name in ("run_id", "gpu_uuid", "ship_matrix_cell"):
        require(isinstance(v1[name], str) and v1[name].strip(), "V1_IDENTITY")
    require(v1["git_dirty"] is False and aba.digest(v1["git_head"], 40) == v1["git_head"], "GIT_HEAD")
    for name in HASHES:
        require(aba.digest(v1[name]) == v1[name], "INVALID_HASH")
    if expected_binary_sha is not None:
        require(v1["binary_sha256"] == aba.digest(expected_binary_sha), "STALE_BINARY")
    require(v1["lease_job_verified"] is True and aba.count(v1, "i2_violations") == 0, "LEASE")
    parity = v1["g1_parity"]
    require(all(aba.count(parity, name) == 512 for name in ("required", "ref_cold", "cold_warm"))
            and parity["short_warm_idx0"] is True, "PARITY")
    sku = v1["sku"]
    require(sku in ("standard", "compact_dual_bank"), "INVALID_SKU")
    if sku == "compact_dual_bank":
        label = v1["sku_label"]
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,63}", label)
                and not re.search(r"standard|(^|[^a-z0-9])std([^a-z0-9]|$)", label.lower()), "INVALID_SKU")
    kld = v1["g2_kld"]
    require(aba.count(kld, "corpus_chunks") > 0 and aba.number(kld["unweighted_mean"])
            <= aba.number(kld["ceiling"], True) <= LIMITS[sku][0], "V1_KLD")
    np8 = v1["g3_np8"]
    require(aba.count(np8, "completed") == 8 and aba.count(np8, "errors") == 0
            and aba.number(np8["agg_toks_lcb95"]) >= 1 and aba.number(np8["p95_lat_ucb95"], True) <= 1,
            "NP8")
    borrow = v1["g4_borrow"]
    require(borrow["effective_on"] is borrow_expected and aba.count(borrow, "split_skips") == 0
            and all((aba.count(borrow, k) > 0) == borrow_expected for k in ("bytes_used", "hits")), "BORROW")
    delta = v1["g5_delta"]
    gap = delta["strata_v0236_gap_pct"]
    require(aba.digest(delta["baseline_head"], 40) == delta["baseline_head"]
            and aba.count(delta, "pairs") >= 5 and aba.number(delta["e2e_lcb95"], True)
            and type(gap) in (int, float) and math.isfinite(gap), "BASELINE")
    hygiene = v1["bench_hygiene"]
    require(hygiene["decode_bucket"] == hygiene["baseline_bucket"] == "cold_novel"
            and hygiene["buckets_blended"] is False and hygiene["matched_baseline"] is True
            and hygiene["prompt_cache_cleared"] is True and hygiene["copy_span_inflation"] is False
            and isinstance(hygiene["quant"], str) and hygiene["quant"].strip(), "BENCH_HYGIENE")
    for k in ("prefill_tps", "decode_tps", "cold_novel_geomean"):
        aba.number(hygiene[k], True)


def check_t0(t0):
    raw = MANIFEST.read_bytes()
    require(t0["manifest_sha256"] == hashlib.sha256(raw).hexdigest(), "STALE_MANIFEST")
    manifest = load_json(raw)
    slot = manifest["slots"][-1]
    require(isinstance(t0["slot"], str) and t0["slot"] == slot["slot"]
            and slot["slot"].isdigit() and int(slot["slot"]) >= 7
            and t0["hygiene_passed"] is True, "T0_HYGIENE")
    require(aba.count(t0, "upstream") == len(manifest["upstream_allowlist"])
            and aba.count(t0, "added") == slot["running_added_count"], "T0_COUNTS")
    for name in ("required_ctests", "build_targets"):
        require(isinstance(t0[name], list) and sorted(t0[name]) == sorted(manifest[name]), "T0_INVENTORY")
    mutation = t0["mutation"]
    valid, killed, critical = (aba.count(mutation, k) for k in ("valid", "killed", "critical_valid"))
    require(mutation["passed"] is True and 0 < valid and killed <= valid and killed * 100 >= valid * 85
            and aba.count(mutation, "survived") == valid - killed
            and aba.count(mutation, "critical_killed") == critical <= killed
            and mutation["uncovered"] == [], "T0_MUTATION")


def check_t2(v1, envelope):
    required = SUITES | ({"mxfp8"} if aba.flag(envelope, "require_sm120") else set())
    seen = set()
    for cell in unique_rows(envelope["t2"], "suite"):
        require(cell["binary_sha256"] == v1["binary_sha256"] and cell["gpu_uuid"] == v1["gpu_uuid"]
                and cell["verdict"] == "PASS" and cell["skipped"] is False
                and type(cell["exit_code"]) is int and cell["exit_code"] == 0, "CUDA_PARITY")
        seen.add(cell["suite"])
    require(seen == required, "CUDA_INVENTORY")


def check_np8(summary, pairs):
    throughput, latency = [], []
    for pair in unique_rows(pairs, "pair_id"):
        a, b = pair["A"], pair["B"]
        for cell in (a, b):
            require(aba.count(cell, "completed") == 8 and aba.count(cell, "errors") == 0, "NP8_CELL")
        throughput.append(aba.number(b["agg_tps"], True) / aba.number(a["agg_tps"], True))
        latency.append(aba.number(a["p95"], True) / aba.number(b["p95"], True))
    require(len(pairs) >= 5, "NP8_PAIRS")
    rate, tail = aba.paired_stats(throughput), aba.paired_stats(latency)
    require(all(s["n"] >= s["n_req"] and s["s_r"] <= 0.020 and s["L"] >= 1 for s in (rate, tail)),
            "NP8_REGRESSION")
    same(summary["agg_toks_lcb95"], rate["L"], "NP8_FORGED_L")
    same(summary["p95_lat_ucb95"], 1 / tail["L"], "NP8_FORGED_U")


def check_t3(v1, run):
    delta = v1["g5_delta"]
    require(run["baseline_head"] == delta["baseline_head"] and run["binary_sha256"] == v1["binary_sha256"]
            and run["prompt_set_sha256"] == v1["prompt_set_sha256"], "T3_IDENTITY")
    require(set(run["buckets"]) == set(aba.BUCKETS) and set(run["arms"]) == {"A", "B"}, "T3_INVENTORY")
    require(run["mode"] in ("R", "S"), "T3_MODE")
    check_np8(v1["g3_np8"], run["np8"])
    for arm in run["arms"].values():
        require(arm["model_sha256"] == v1["model_sha256"] and arm["gpu_uuid"] == v1["gpu_uuid"], "T3_ARM")
    for blocks in run["buckets"].values():
        for block in unique_rows(blocks, "pair_id"):
            require(block.get("metric", "throughput") == "throughput", "T3_METRIC")
    audit = aba.evaluate_run(run, mode=run["mode"])
    require(audit["verdict"] == "PASS", "T3_" + ",".join(audit["reasons"]))
    require(audit["env_sha256"]["B"] == v1["env_sha256"], "T3_ENV")
    require(set(run["L"]) == set(aba.BUCKETS), "T3_BOUNDS")
    for name, stats in audit["buckets"].items():
        same(run["L"][name], stats["L"], "T3_FORGED_L")
    cold = audit["buckets"]["cold_novel"]
    require(cold["n"] == delta["pairs"] and cold["geomean"] >= 1, "T3_COLD")
    same(delta["e2e_lcb95"], cold["L"], "T3_E2E")
    for section in (v1["bench_hygiene"], delta):
        if "cold_novel_geomean_ratio" in section:
            same(section["cold_novel_geomean_ratio"], cold["geomean"], "T3_RATIO")
    blocks = run["buckets"]["cold_novel"]
    strata = aba.paired_stats([b["B"]["tps"] / aba.number(b["strata_tps"], True) for b in blocks])
    gap = 100 * (1 - strata["geomean"])
    require(math.isclose(gap, delta["strata_v0236_gap_pct"], abs_tol=1e-10), "STRATA_GAP")
    closed = delta.get("strata_gap_closed", False)
    require(type(closed) is bool and (not closed or (strata["L"] >= 1 and strata["s_r"] <= 0.020
            and strata["n"] >= strata["n_req"])), "UNVERIFIED_CLOSURE")
    require(not aba.flag(v1, "frontier_claim") or cold["L"] >= 1.10 or closed, "FRONTIER")
    return cold["L"]


def check_t4(v1, report):
    profile = report["profile"]
    require(profile == v1["sku"] or (profile == "exact" and v1["sku"] == "standard"), "T4_PROFILE")
    require(report["model_sha256"] == v1["model_sha256"] and report["binary_sha256"] == v1["binary_sha256"]
            and report["prompt_set_sha256"] == v1["prompt_set_sha256"], "T4_IDENTITY")
    result = evaluate_kld_report(report, profile)
    require(result["verdict"] == "PASS", "T4_" + ",".join(result["reasons"]))
    wiki = result["slices"]["wikitext2"]
    require(wiki["chunks"] == v1["g2_kld"]["corpus_chunks"], "T4_CHUNKS")
    same(v1["g2_kld"]["unweighted_mean"], wiki["mean_kld"], "T4_MEAN")


def verify_envelope(v1, envelope, key, expected_binary_sha=None):
    try:
        body = {k: v for k, v in envelope.items() if k != "hmac_sha256"}
        require(hmac.compare_digest(signature(body, key), envelope["hmac_sha256"]), "INVALID_HMAC")
        require(body["schema"] == SCHEMA and body["v1_sha256"] == sha256(v1), "V1_BINDING")
        require(set(body) == {*IDENTITY, "schema", "v1_sha256", "borrow_expected", "require_sm120",
                              "t0", "t2", "t3", "t4"}, "V2_FIELDS")
        require(all(body[k] == v1[k] for k in IDENTITY), "IDENTITY_MISMATCH")
        check_v1(v1, aba.flag(body, "borrow_expected"), expected_binary_sha)
        check_t0(body["t0"])
        check_t2(v1, body)
        lower = check_t3(v1, body["t3"])
        check_t4(v1, body["t4"])
        return {"verdict": "PASS", "reasons": [], "e2e_lcb95": lower, "v1_sha256": body["v1_sha256"]}
    except INVALID + (OSError,) as exc:
        return {"verdict": "FAIL", "reasons": [str(exc) or "INVALID_EVIDENCE"]}


def main():
    parser = argparse.ArgumentParser(description="Verify a signed Fleet v2 envelope against its v1 receipt.")
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--hmac-key-env", required=True)
    parser.add_argument("--expected-binary-sha")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        v1, v2 = (load_json(p.read_text(encoding="utf-8")) for p in (args.v1, args.v2))
        key = os.environ.get(args.hmac_key_env, "").encode("utf-8")
        result = verify_envelope(v1, v2, key, args.expected_binary_sha)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"verdict": "FAIL", "reasons": [str(exc)]}
    if args.json:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        print(result["verdict"], *result["reasons"])
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
