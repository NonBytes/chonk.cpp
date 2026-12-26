import copy
import json
import math
import subprocess
import sys

import pytest

from scripts import chonk_kld_gate as gate


def report(profile="standard"):
    slices = {}
    for name, n in (("wikitext2", 16), ("code_math", 8), ("end_of_thinking", 4)):
        rows = []
        for i in range(n):
            row = dict(chunk_id=f"{name}-{i}", corpus=name, token_count=512, truncated=False,
                       mean_kld=0.0 if profile == "exact" else 0.004)
            if name == "end_of_thinking":
                row.update(boundary="</think>", token_count=1)
            rows.append(row)
        slices[name] = rows
    state = dict(swa={str(i): [f"{i:064x}", "a" * 64] for i in range(27, 54)},
                 kda="b" * 64, conv="c" * 64, csa={str(i): f"{i:064x}" for i in range(4)},
                 engram="e" * 64)
    prompts = [dict(prompt_id="p0", tokens=list(range(128)), output='{"answer":42}',
                    schema={"answer": "integer"}, finish_reason="stop", valid=True)]
    return dict(profile=profile, exact_id_match=True, require_bitwise_exact=False,
                slices=slices, prompts=prompts, live_state=dict(ref=state, candidate=copy.deepcopy(state)))


def reject(data, reason=None):
    result = gate.evaluate_kld_report(data, data["profile"])
    assert result["verdict"] == "FAIL", result
    if reason:
        assert reason in result["reasons"], result
    return result


def test_full_vocab_fp64():
    assert gate.kl_fp64([1, 2, 3], [1, 2, 3]) == 0
    expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert gate.kl_fp64([math.log(3), 0], [0, 0]) == pytest.approx(expected, abs=1e-15)
    for shift in (-10000, 10000):
        assert gate.kl_fp64([shift + 2, shift], [-shift, 1 - shift]) == gate.kl_fp64([2, 0], [0, 1])
    assert gate.kl_fp64([0, -10000], [-10000, 0]) == 10000
    ref = [2] * 64 + [1, -3]
    cand = [2] * 64 + [-3, 1]
    assert gate.kl_fp64(ref[:64], cand[:64]) == 0
    assert gate.kl_fp64(ref, cand) > 0.001


@pytest.mark.parametrize("ref,cand", [([], []), ([1], [1, 2]), ([math.nan], [0]),
                                      ([0], [math.inf]), ([-math.inf], [0]), ([True], [1])])
def test_bad_logits(ref, cand):
    with pytest.raises(ValueError):
        gate.kl_fp64(ref, cand)


@pytest.mark.parametrize("profile,limits", [
    ("exact", (0.0005, 0.0005, 0.001)),
    ("standard", (0.0100, 0.0150, 0.025)),
    ("compact_dual_bank", (0.0500, 0.0800, 0.050)),
])
def test_thresholds_and_cli(profile, limits, tmp_path):
    data = report(profile)
    for rows, limit in zip(data["slices"].values(), limits):
        for row in rows:
            row["mean_kld"] = limit
    result = gate.evaluate_kld_report(data, profile)
    assert result["verdict"] == "PASS", result
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    command = [sys.executable, gate.__file__, "--input", path, "--profile", profile, "--json"]
    assert json.loads(subprocess.check_output(command)) == result
    path.write_text('{"a":1,"a":2}')
    proc = subprocess.run(command, capture_output=True)
    assert proc.returncode == 1 and json.loads(proc.stdout)["reasons"] == ["DUPLICATE_JSON_KEY"]
    for name, rows in data["slices"].items():
        rows[0]["mean_kld"] *= 1.01
        reject(data, name + ":MEAN_KLD")


def test_exact_contract():
    data = report("exact")
    data["require_bitwise_exact"] = True
    assert gate.evaluate_kld_report(data, "exact")["verdict"] == "PASS"
    data["slices"]["code_math"][0]["mean_kld"] = 1e-12
    reject(data, "BITWISE_DRIFT")
    data.update(require_bitwise_exact=False, exact_id_match=False)
    reject(data, "GREEDY_ID_MISMATCH")


def test_ucb_rejects_passing_unweighted_mean():
    data = report()
    rows = data["slices"]["wikitext2"]
    rows[0].update(mean_kld=0.09, token_count=8192)
    result = reject(data, "wikitext2:UCB95")
    stats = result["slices"]["wikitext2"]
    assert stats["mean_kld"] == pytest.approx(0.009375)
    assert stats["ucb95"] == pytest.approx(0.009375 + 1.75305036 * 0.086 / 16)


@pytest.mark.parametrize("change", [
    {"token_count": 0}, {"token_count": 511}, {"truncated": True}, {"corpus": "wrong"},
    {"mean_kld": math.nan}, {"mean_kld": -1}, {"chunk_id": "code_math-1"},
])
def test_bad_chunk(change):
    data = report()
    data["slices"]["code_math"][0].update(change)
    reject(data)


@pytest.mark.parametrize("name", ["code_math", "wikitext2", "end_of_thinking"])
def test_missing_chunk(name):
    data = report()
    del data["slices"][name][1:]
    reject(data, "INSUFFICIENT_COVERAGE")
    del data["slices"][name]
    reject(data, "MISSING_OR_UNEXPECTED_SLICE")


def test_wrong_boundary():
    data = report()
    data["slices"]["end_of_thinking"][0]["boundary"] = "<think>"
    reject(data, "MISSING_BOUNDARY")


@pytest.mark.parametrize("key", ["27", "41", "53", "kda", "conv", "csa", "engram"])
def test_live_state(key):
    data = report()
    state = data["live_state"]["candidate"]
    if key.isdigit():
        state["swa"][key][1] = "f" * 64
    elif key == "csa":
        state["csa"]["3"] = "f" * 64
    else:
        state[key] = "f" * 64
    reject(data, "LIVE_STATE_MISMATCH")


def test_missing_state_on_both_sides():
    data = report()
    for state in data["live_state"].values():
        del state["swa"]["27"]
    reject(data, "LIVE_STATE_MISMATCH")


def test_loop_detection():
    data = report()
    tokens = list(range(20)) * 11 + list(range(100, 380))
    assert gate.compute_loop_rate(tokens) == 0.44
    assert gate.compute_loop_rate(list(range(16)) * 2) == 0
    distant = sum((list(range(16)) + list(range(i, i + 256)) for i in (100, 400, 700)), [])
    assert gate.compute_loop_rate(distant) == 0
    data["prompts"][0]["tokens"] = tokens
    reject(data, "PROMPT_LOOP")


@pytest.mark.parametrize("profile,valid,maximum", [("standard", 98, 0.01), ("compact_dual_bank", 95, 0.02)])
def test_corpus_contract(profile, valid, maximum):
    data = report(profile)
    prompt = data["prompts"][0]
    data["prompts"] = [dict(prompt, prompt_id=str(i), valid=i < valid) for i in range(100)]
    assert gate.evaluate_kld_report(data, profile)["verdict"] == "PASS"
    data["prompts"][0]["valid"] = False
    reject(data, "VALID_OUTPUT_RATE")
    data["prompts"] = [prompt]
    prompt["tokens"] = list(range(16)) * 3 + list(range(100, 100 + int(48 / maximum) - 48))
    assert gate.evaluate_kld_report(data, profile)["verdict"] == "PASS"
    prompt["tokens"].pop()
    reject(data, "CORPUS_LOOP")


@pytest.mark.parametrize("change,reason", [
    ({"output": '{"answer":0,"answer":42}'}, "DUPLICATE_JSON_KEY"),
    ({"output": '{"answer":true}'}, "SCHEMA_FAILURE"),
    ({"output": '{"answer":1e999}'}, "NONFINITE_JSON"),
    ({"output": '{"answer":42,"extra":0}'}, "SCHEMA_FAILURE"),
    ({"finish_reason": "length"}, "TERMINATION_FAILURE"),
])
def test_output_contract(change, reason):
    data = report()
    data["prompts"][0].update(change)
    reject(data, reason)
