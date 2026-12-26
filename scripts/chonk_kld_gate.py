import argparse
import json
import math
import statistics
from collections import defaultdict, deque
from pathlib import Path

if __package__:
    from .chonk_aba_harness import count, digest, flag, number, t_095
else:
    from chonk_aba_harness import count, digest, flag, number, t_095


SLICES = {"wikitext2": (16, 512), "code_math": (8, 512), "end_of_thinking": (2, 1)}
LIMITS = {
    "exact": (0.0005, 0.0005, 0.001),
    "standard": (0.0100, 0.0150, 0.025),
    "compact_dual_bank": (0.0500, 0.0800, 0.050),
}
JSON_TYPES = {"string": (str,), "integer": (int,), "number": (int, float),
              "boolean": (bool,), "array": (list,), "object": (dict,), "null": (type(None),)}
INVALID = (KeyError, ValueError, TypeError, AttributeError, ArithmeticError, RecursionError)


def require(ok, code):
    if not ok:
        raise ValueError(code)


def load_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    def finite(token):
        value = float(token)
        require(math.isfinite(value), "NONFINITE_JSON")
        return value

    return json.loads(text, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def kl_fp64(ref_logits, cand_logits):
    def log_probs(values):
        require(all(type(x) in (int, float) and math.isfinite(x) for x in values), "INVALID_LOGIT")
        peak = max(values)
        shifted = [float(x) - peak for x in values]
        scale = math.log(math.fsum(map(math.exp, shifted)))
        return [x - scale for x in shifted]

    require(len(ref_logits) and len(ref_logits) == len(cand_logits), "INVALID_VOCABULARY")
    ref, cand = log_probs(ref_logits), log_probs(cand_logits)
    kl = math.fsum(math.exp(p) * (p - q) for p, q in zip(ref, cand))
    require(math.isfinite(kl), "INVALID_KLD")
    return max(0.0, kl)


def compute_loop_rate(tokens, ngram=16, window=256, min_repeats=3):
    require(0 < ngram <= window and min_repeats >= 2, "INVALID_LOOP_PARAMETERS")
    require(len(tokens) and all(type(t) is int and t >= 0 for t in tokens), "INVALID_TOKENS")
    starts = defaultdict(deque)
    covered = bytearray(len(tokens))
    for i in range(len(tokens) - ngram + 1):
        positions = starts[tuple(tokens[i:i + ngram])]
        while positions and positions[0] < i + ngram - window:
            positions.popleft()
        positions.append(i)
        if len(positions) == min_repeats:
            for pos in positions:
                covered[pos:pos + ngram] = b"\x01" * ngram
            positions.popleft()
    return sum(covered) / len(tokens)


def check_state(state):
    try:
        ref, cand = state["ref"], state["candidate"]
        require(ref == cand and set(ref) == {"swa", "kda", "conv", "csa", "engram"}, "state")
        require(set(ref["swa"]) == {str(i) for i in range(27, 54)}, "swa")
        require(set(ref["csa"]) == {"0", "1", "2", "3"}, "csa")
        for pages in ref["swa"].values():
            require(isinstance(pages, list) and pages, "pages")
            for page in pages:
                digest(page)
        for value in (*ref["csa"].values(), ref["kda"], ref["conv"], ref["engram"]):
            digest(value)
    except INVALID as exc:
        raise ValueError("LIVE_STATE_MISMATCH") from exc


def unique_rows(rows, key):
    require(isinstance(rows, list) and rows, "MISSING_ROWS")
    seen = set()
    for row in rows:
        name = row[key]
        require(isinstance(name, str) and name.strip() and name not in seen, "INVALID_OR_DUPLICATE_ID")
        seen.add(name)
        yield row


def slice_stats(name, rows, limit, bitwise):
    minimum, size = SLICES[name]
    values = []
    tokens = 0
    for row in unique_rows(rows, "chunk_id"):
        require(row["corpus"] == name, "WRONG_CORPUS")
        if name == "end_of_thinking":
            require(row["boundary"] == "</think>", "MISSING_BOUNDARY")
        n = count(row, "token_count")
        require(n >= size and not flag(row, "truncated"), "TRUNCATED_CHUNK")
        value = number(row["mean_kld"])
        require(not bitwise or value == 0.0, "BITWISE_DRIFT")
        values.append(value)
        tokens += n
    n = len(values)
    require(n >= minimum and tokens >= minimum * size, "INSUFFICIENT_COVERAGE")
    mean = statistics.fmean(values)
    upper = mean + t_095(n - 1) * statistics.stdev(values) / math.sqrt(n)
    require(math.isfinite(upper), "INVALID_UCB95")
    return dict(chunks=n, tokens=tokens, mean_kld=mean, ucb95=upper, threshold=limit)


def prompt_stats(prompts):
    looped = total = valid = 0
    for prompt in unique_rows(prompts, "prompt_id"):
        tokens = prompt["tokens"]
        require(isinstance(tokens, list), "INVALID_TOKENS")
        rate = compute_loop_rate(tokens)
        require(rate <= 0.10, "PROMPT_LOOP")
        looped += round(rate * len(tokens))
        total += len(tokens)
        require(prompt["finish_reason"] in ("stop", "eos"), "TERMINATION_FAILURE")
        output = prompt["output"]
        require(isinstance(output, str) and output.strip(), "EMPTY_OUTPUT")
        schema = prompt["schema"]
        if schema is not None:
            obj = load_json(output)
            require(isinstance(schema, dict) and schema and isinstance(obj, dict)
                    and obj.keys() == schema.keys()
                    and all(type(obj[k]) in JSON_TYPES.get(t, ()) for k, t in schema.items()),
                    "SCHEMA_FAILURE")
        valid += flag(prompt, "valid")
    return looped / total, valid / len(prompts)


def evaluate_kld_report(report, profile):
    reasons = []
    result = {"verdict": "FAIL", "profile": profile, "slices": {}, "reasons": reasons}
    try:
        require(profile in LIMITS and report.get("profile", profile) == profile, "PROFILE_MISMATCH")
        bitwise = report.get("require_bitwise_exact", False)
        require(type(bitwise) is bool and (not bitwise or profile == "exact"), "INVALID_EXACT_MODE")
        if profile == "exact":
            require(flag(report, "exact_id_match"), "GREEDY_ID_MISMATCH")
        require(set(report["slices"]) == set(SLICES), "MISSING_OR_UNEXPECTED_SLICE")
        for name, limit in zip(SLICES, LIMITS[profile]):
            stats = slice_stats(name, report["slices"][name], limit, bitwise)
            result["slices"][name] = stats
            if stats["mean_kld"] > limit:
                reasons.append(name + ":MEAN_KLD")
            if stats["ucb95"] > 1.10 * limit:
                reasons.append(name + ":UCB95")
        check_state(report["live_state"])
        loops, valid = prompt_stats(report["prompts"])
        result.update(loop_rate=loops, valid_output_rate=valid)
        if loops > (0.01 if profile == "standard" else 0.02):
            reasons.append("CORPUS_LOOP")
        if valid < {"exact": 1.0, "standard": 0.98, "compact_dual_bank": 0.95}[profile]:
            reasons.append("VALID_OUTPUT_RATE")
        if not reasons:
            result["verdict"] = "PASS"
    except INVALID as exc:
        reasons.append(str(exc) or "INVALID_EVIDENCE")
    return result


def main():
    parser = argparse.ArgumentParser(description="Check full-vocabulary chunk means, prompts and live state.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--profile", choices=LIMITS, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = evaluate_kld_report(load_json(args.input.read_text(encoding="utf-8")), args.profile)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"verdict": "FAIL", "reasons": [str(exc)]}
    if args.json:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        print(result["verdict"], *result["reasons"])
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
