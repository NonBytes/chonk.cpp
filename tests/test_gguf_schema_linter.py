"""Offline unit tests for scripts/lint_gguf_schema.py."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lint_gguf_schema as lgs  # noqa: E402


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_synthetic_gguf(
    path: Path,
    *,
    arch: str | None,
    tensors: list[tuple[str, tuple[int, ...], int]],
    extra_kv: list[tuple[str, int, bytes]] | None = None,
) -> Path:
    """Write a minimal valid GGUF v3 header with arbitrary tensor metadata."""
    kv_entries: list[bytes] = []
    if arch is not None:
        kv_entries.append(_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str(arch))
    for key, val_type, payload in extra_kv or []:
        kv_entries.append(_gguf_str(key) + struct.pack("<I", val_type) + payload)

    tensor_entries: list[bytes] = []
    offset = 0
    for name, dims, type_id in tensors:
        entry = _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            entry += struct.pack("<Q", d)
        entry += struct.pack("<IQ", type_id, offset)
        tensor_entries.append(entry)
        offset += 64

    header = (
        b"GGUF"
        + struct.pack("<IQQ", 3, len(tensors), len(kv_entries))
        + b"".join(kv_entries)
        + b"".join(tensor_entries)
    )
    path.write_bytes(header)
    return path


def test_valid_hy41_multishard_passes_fast(tmp_path: Path) -> None:
    shard1 = write_synthetic_gguf(
        tmp_path / "Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("token_embd.weight", (4096, 128000), 14),             # Q6_K
            ("output_norm.weight", (4096,), 0),                    # F32
            ("blk.0.attn_norm.weight", (4096,), 0),                # F32
            ("blk.0.engram_lookup_norm.weight", (4096,), 0),       # F32
            ("blk.0.ffn_gate_inp.weight", (4096, 256), 0),         # F32
            ("blk.0.exp_probs_b.bias", (256,), 0),                 # F32
            ("blk.0.indexer.proj.weight", (4096, 128), 0),         # F32
            ("blk.0.indexer.k_norm.weight", (128,), 0),            # F32
            ("blk.0.ffn_gate_exps.weight", (4096, 2048, 256), 22), # IQ2_S
            ("blk.0.ffn_down_exps.weight", (2048, 4096, 256), 18), # IQ3_XXS
        ],
    )
    shard2 = write_synthetic_gguf(
        tmp_path / "Hy4.1-flash-IQ2_M-Q6p-00002-of-00002.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("per_layer_token_embd.weight", (4096, 1000000), 20),  # IQ4_NL Engram
        ],
    )
    t0 = time.monotonic()
    report = lgs.lint_gguf_paths([shard1, shard2])
    elapsed = time.monotonic() - t0
    assert report.ok, report.to_dict()
    assert report.arch == "hy_v4_flash"
    assert report.total_tensors == 11
    assert elapsed < 1.0


def test_bare_and_missing_exp_probs_b_bias_fail_closed(tmp_path: Path) -> None:
    p = write_synthetic_gguf(
        tmp_path / "broken_bias.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("blk.0.ffn_gate_inp.weight", (4096, 256), 0),
            ("blk.0.exp_probs_b", (256,), 0),               # bare (missing .bias)
            ("blk.1.ffn_gate_inp.weight", (4096, 256), 0),  # missing blk.1.exp_probs_b.bias
        ],
    )
    report = lgs.lint_gguf_paths([p])
    assert not report.ok
    assert any("blk.0.exp_probs_b" in item for item in report.bare_exp_probs_b)
    assert set(report.missing_exp_probs_b_bias) == {"blk.0.exp_probs_b.bias", "blk.1.exp_probs_b.bias"}


def test_non_f32_norms_routers_and_indexers_fail_closed(tmp_path: Path) -> None:
    p = write_synthetic_gguf(
        tmp_path / "broken_types.gguf",
        arch="nemochonk",
        tensors=[
            ("blk.0.attn_norm.weight", (4096,), 30),           # BF16 norm -> FAIL
            ("blk.0.engram_lookup_norm.weight", (4096,), 30),  # BF16 norm -> FAIL
            ("blk.0.ffn_gate_inp.weight", (4096, 512), 8),     # Q8_0 router -> FAIL
            ("blk.0.exp_probs_b.bias", (512,), 1),             # F16 router bias -> FAIL
            ("blk.0.indexer.proj.weight", (4096, 128), 1),     # F16 indexer -> FAIL
            ("blk.0.ffn_up_exps.weight", (4096, 2048, 512), 39),  # MXFP4 allowed
        ],
    )
    report = lgs.lint_gguf_paths([p])
    assert not report.ok
    assert len(report.non_f32_norms) == 2
    assert len(report.non_f32_routers) == 2
    assert len(report.non_f32_indexers) == 1
    assert not report.missing_exp_probs_b_bias


def test_cli_json_pass_and_fail_exit_codes(tmp_path: Path) -> None:
    ok_file = write_synthetic_gguf(
        tmp_path / "ok.gguf",
        arch="nemochonk",
        tensors=[
            ("blk.0.attn_norm.weight", (4096,), 0),
            ("blk.0.ffn_gate_inp.weight", (4096, 512), 0),
            ("blk.0.exp_probs_b.bias", (512,), 0),
        ],
    )
    bad_file = write_synthetic_gguf(
        tmp_path / "bad.gguf",
        arch="nemochonk",
        tensors=[
            ("blk.0.attn_norm.weight", (4096,), 30),
            ("blk.0.ffn_gate_inp.weight", (4096, 512), 0),
        ],
    )
    proc_ok = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "lint_gguf_schema.py"), str(ok_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert json.loads(proc_ok.stdout)["ok"] is True

    proc_bad = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "lint_gguf_schema.py"), str(bad_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    payload = json.loads(proc_bad.stdout)
    assert payload["ok"] is False
    assert payload["non_f32_norms"]
    assert payload["missing_exp_probs_b_bias"] == ["blk.0.exp_probs_b.bias"]


_LING32 = {
    "blk.0.attn_norm.weight": 0,
    "blk.0.ssm_beta.weight": 0,
    "blk.7.attn_gate.weight": 0,
    "blk.7.attn_k_b.weight": 14,
    "blk.7.attn_v_b.weight": 14,
    "blk.7.ffn_gate_inp.weight": 0,
    "blk.7.exp_probs_b.bias": 0,
    "blk.7.ffn_up_exps.weight": 22,
}
_LING33_INDEXERS = {
    "blk.7.indexer.attn_q_b.weight": 0,
    "blk.7.indexer.attn_k.weight": 0,
    "blk.7.indexer.k_norm.weight": 0,
    "blk.7.indexer.k_norm.bias": 0,
    "blk.7.indexer.proj.weight": 0,
    "blk.7.indexer_compressor_gate.weight": 0,
    "blk.7.indexer_compressor_ape.weight": 0,
}
_LING33 = _LING32 | _LING33_INDEXERS


def _ling_dims(name: str) -> tuple[int, ...]:
    if name.endswith(("attn_k_b.weight", "attn_v_b.weight", "ffn_up_exps.weight")):
        return (64, 512, 32)
    if name.endswith(("k_norm.weight", "k_norm.bias", "attn_norm.weight", "exp_probs_b.bias", "exp_probs_b")):
        return (128,)
    return (256, 128)


def _ling_header(
    path: Path,
    types: dict[str, int],
    extra_kv: list[tuple[str, int, bytes]] | None = None,
    dims_override: dict[str, tuple[int, ...]] | None = None,
) -> Path:
    overrides = dims_override or {}
    return write_synthetic_gguf(
        path,
        arch="bailingmoe3",
        tensors=[(name, overrides.get(name, _ling_dims(name)), dtype) for name, dtype in types.items()],
        extra_kv=extra_kv,
    )


def _kv_u32(key: str, val: int) -> tuple[str, int, bytes]:
    return (key, 4, struct.pack("<I", val))


def _kv_bool_array(key: str, vals: list[bool]) -> tuple[str, int, bytes]:
    return (key, 9, struct.pack("<IQ", 7, len(vals)) + b"".join(struct.pack("<?", v) for v in vals))


def _kv_u32_array(key: str, vals: list[int]) -> tuple[str, int, bytes]:
    return (key, 9, struct.pack("<IQ", 4, len(vals)) + b"".join(struct.pack("<I", v) for v in vals))


def _lint_json(capsys: pytest.CaptureFixture[str], *paths: Path, expected: int) -> dict:
    status = lgs.main(["--json", *map(str, paths)])
    payload = json.loads(capsys.readouterr().out)
    assert status == expected, payload
    assert payload["ok"] is (expected == 0)
    return payload


@pytest.mark.parametrize("types", [_LING32, _LING33], ids=["ling-3.2", "ling-3.3"])
def test_valid_bailingmoe3(tmp_path, capsys, types):
    _lint_json(capsys, _ling_header(tmp_path / "ling.gguf", types), expected=0)


@pytest.mark.parametrize("bare", [False, True])
def test_bailingmoe3_missing_router_bias(tmp_path, capsys, bare):
    types = _LING32.copy()
    del types["blk.7.exp_probs_b.bias"]
    if bare:
        types["blk.7.exp_probs_b"] = 0
    report = _lint_json(capsys, _ling_header(tmp_path / "ling.gguf", types), expected=1)
    assert report["missing_exp_probs_b_bias"] == ["blk.7.exp_probs_b.bias"]
    assert bool(report["bare_exp_probs_b"]) is bare


@pytest.mark.parametrize("dtype", [1, 14])
def test_bailingmoe3_non_f32_indexer(tmp_path, capsys, dtype):
    name = "blk.7.indexer.attn_k.weight"
    path = _ling_header(tmp_path / "ling.gguf", _LING33 | {name: dtype})
    report = _lint_json(capsys, path, expected=1)
    assert report["non_f32_indexers"] == [f"{name}={lgs.GGML_TYPE_NAMES[dtype]} (expected F32)"]


@pytest.mark.parametrize("missing", [*_LING33_INDEXERS, "blk.7.attn_k_b.weight", "blk.7.attn_v_b.weight"])
def test_bailingmoe3_incomplete_csa(tmp_path, capsys, missing):
    types = _LING33.copy()
    del types[missing]
    report = _lint_json(capsys, _ling_header(tmp_path / "ling.gguf", types), expected=1)
    assert missing in report["incomplete_bailing3_csa_layers"][0]


@pytest.mark.parametrize("trigger", ["blk.8.indexer.extra.weight", "blk.8.indexer_compressor_extra.weight"])
def test_bailingmoe3_csa_per_layer_across_shards(tmp_path, capsys, trigger):
    a = _ling_header(tmp_path / "a.gguf", _LING32)
    b = _ling_header(tmp_path / "b.gguf", _LING33_INDEXERS)
    _lint_json(capsys, a, b, expected=0)
    c = _ling_header(tmp_path / "c.gguf", {trigger: 0})
    report = _lint_json(capsys, a, b, c, expected=1)
    layer, = report["incomplete_bailing3_csa_layers"]
    assert "blk.8.indexer.attn_k.weight" in layer
    assert "blk.8.attn_v_b.weight" in layer


def test_bailingmoe3_metadata_indexer_key_length_fails_closed_without_tensors(tmp_path, capsys):
    kv_only = [_kv_u32("bailingmoe3.attention.indexer.key_length", 128)]
    report = _lint_json(capsys, _ling_header(tmp_path / "no_idx.gguf", _LING32, extra_kv=kv_only), expected=1)
    assert report["incomplete_bailing3_csa_layers"]

    kv_types = kv_only + [_kv_bool_array("bailingmoe3.attention.indexer.types", [False] * 7 + [True])]
    report_t = _lint_json(capsys, _ling_header(tmp_path / "no_idx_types.gguf", _LING32, extra_kv=kv_types), expected=1)
    assert "blk.7" in report_t["incomplete_bailing3_csa_layers"][0]

    _lint_json(capsys, _ling_header(tmp_path / "ok_idx_types.gguf", _LING33, extra_kv=kv_types), expected=0)


@pytest.mark.parametrize("use_types", [True, False], ids=["indexer_types", "head_count_kv_fallback"])
def test_bailingmoe3_metadata_missing_second_csa_layer_fails_closed(tmp_path, capsys, use_types):
    extra_kv = [_kv_u32("bailingmoe3.attention.indexer.key_length", 128)]
    if use_types:
        extra_kv.append(
            _kv_bool_array("bailingmoe3.attention.indexer.types", [False] * 7 + [True] + [False] * 7 + [True])
        )
    else:
        extra_kv.append(
            _kv_u32_array("bailingmoe3.attention.head_count_kv", [0] * 7 + [1] + [0] * 7 + [1])
        )
    types = _LING33 | {"blk.15.attn_k_b.weight": 14, "blk.15.attn_v_b.weight": 14}
    report = _lint_json(capsys, _ling_header(tmp_path / "missing_blk15.gguf", types, extra_kv=extra_kv), expected=1)
    layer, = report["incomplete_bailing3_csa_layers"]
    assert layer.startswith("blk.15 missing ")
    assert "blk.15.indexer.attn_k.weight" in layer


@pytest.mark.parametrize("include_types", [True, False], ids=["with_indexer_types", "head_count_kv_excludes_mtp"])
def test_bailingmoe3_valid_csa_pack_with_mtp_layer_passes(tmp_path, capsys, include_types):
    extra_kv = [
        _kv_u32("bailingmoe3.attention.indexer.key_length", 128),
        _kv_u32("bailingmoe3.nextn_predict_layers", 1),
        _kv_u32_array("bailingmoe3.attention.head_count_kv", [0] * 7 + [1, 1]),
    ]
    if include_types:
        extra_kv.append(_kv_bool_array("bailingmoe3.attention.indexer.types", [False] * 7 + [True]))
    types = _LING33 | {
        "blk.8.attn_norm.weight": 0,
        "blk.8.attn_k_b.weight": 14,
        "blk.8.attn_v_b.weight": 14,
        "blk.8.ffn_gate_inp.weight": 0,
        "blk.8.exp_probs_b.bias": 0,
    }
    _lint_json(capsys, _ling_header(tmp_path / "valid_mtp.gguf", types, extra_kv=extra_kv), expected=0)


@pytest.mark.parametrize("types", [_LING32, _LING33], ids=["ling-3.2", "ling-3.3"])
@pytest.mark.parametrize("name", ["blk.0.ssm_beta.weight", "blk.7.attn_gate.weight"])
def test_bailingmoe3_non_f32_small_gates(tmp_path, capsys, types, name):
    path = _ling_header(tmp_path / "ling.gguf", types | {name: 1})
    report = _lint_json(capsys, path, expected=1)
    assert report["non_f32_small_gates"] == [f"{name}=F16 (expected F32)"]


def test_bailingmoe3_optional_gates_and_legacy_f32_checks(tmp_path, capsys):
    types = _LING32.copy()
    del types["blk.0.ssm_beta.weight"], types["blk.7.attn_gate.weight"]
    _lint_json(capsys, _ling_header(tmp_path / "legacy.gguf", types), expected=0)
    types.update({"blk.0.attn_norm.weight": 1, "blk.7.ffn_gate_inp.weight": 14})
    report = _lint_json(capsys, _ling_header(tmp_path / "bad.gguf", types), expected=1)
    assert report["non_f32_norms"] and report["non_f32_routers"]
    assert not report["incomplete_bailing3_csa_layers"]


def test_other_arch_allows_quantized_gates_and_partial_indexers(tmp_path, capsys):
    path = write_synthetic_gguf(
        tmp_path / "other.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("blk.0.ssm_beta.weight", (256,), 1),
            ("blk.7.attn_gate.weight", (256,), 14),
            ("blk.7.indexer.proj.weight", (256, 128), 0),
        ],
    )
    _lint_json(capsys, path, expected=0)


def test_conflicting_archs_across_shards_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s1 = write_synthetic_gguf(
        tmp_path / "shard1.gguf",
        arch="bailingmoe3",
        tensors=[("blk.0.attn_norm.weight", (256,), 0)],
    )
    s2 = write_synthetic_gguf(
        tmp_path / "shard2.gguf",
        arch="hy_v4_flash",
        tensors=[("blk.1.attn_norm.weight", (256,), 0)],
    )
    report = _lint_json(capsys, s1, s2, expected=1)
    assert len(report["conflicting_archs"]) == 2
    joined = " ".join(report["conflicting_archs"])
    assert "bailingmoe3" in joined and "hy_v4_flash" in joined

    s_none = write_synthetic_gguf(
        tmp_path / "shard_none.gguf",
        arch=None,
        tensors=[("blk.1.attn_norm.weight", (256,), 0)],
    )
    ok_report = _lint_json(capsys, s1, s_none, expected=0)
    assert not ok_report["conflicting_archs"]


def test_duplicate_tensors_within_and_across_shards_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dup_single = write_synthetic_gguf(
        tmp_path / "dup_single.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("blk.0.attn_norm.weight", (256,), 0),
            ("blk.0.attn_norm.weight", (256,), 0),
        ],
    )
    rep_single = _lint_json(capsys, dup_single, expected=1)
    assert len(rep_single["duplicate_tensors"]) == 1
    assert "blk.0.attn_norm.weight" in rep_single["duplicate_tensors"][0]

    s1 = write_synthetic_gguf(
        tmp_path / "s1.gguf",
        arch="hy_v4_flash",
        tensors=[("blk.0.attn_norm.weight", (256,), 0)],
    )
    s2 = write_synthetic_gguf(
        tmp_path / "s2.gguf",
        arch="hy_v4_flash",
        tensors=[("blk.0.attn_norm.weight", (256,), 0)],
    )
    rep_multi = _lint_json(capsys, s1, s2, expected=1)
    assert len(rep_multi["duplicate_tensors"]) == 1
    assert "s1.gguf" in rep_multi["duplicate_tensors"][0]
    assert "s2.gguf" in rep_multi["duplicate_tensors"][0]


@pytest.mark.parametrize("tensor_name,bad_dims", [
    ("blk.7.indexer.k_norm.weight", (1,)),
    ("blk.7.indexer.k_norm.weight", (0,)),
    ("blk.7.indexer.k_norm.weight", (128, 2)),
    ("blk.7.indexer.k_norm.bias", (1,)),
    ("blk.7.indexer.attn_q_b.weight", (256,)),
    ("blk.7.indexer.attn_q_b.weight", (256, 1)),
    ("blk.7.indexer.attn_k.weight", (1,)),
    ("blk.7.indexer.attn_k.weight", (0, 128)),
    ("blk.7.indexer.proj.weight", (256, 1)),
    ("blk.7.indexer_compressor_gate.weight", (256,)),
    ("blk.7.indexer_compressor_ape.weight", (128, 1)),
    ("blk.7.attn_k_b.weight", (64, 512)),
    ("blk.7.attn_k_b.weight", (64, 512, 1)),
    ("blk.7.attn_v_b.weight", (1,)),
    ("blk.7.attn_v_b.weight", (64, 0, 32)),
])
def test_bailingmoe3_invalid_csa_tensor_dims_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tensor_name: str,
    bad_dims: tuple[int, ...],
) -> None:
    path = _ling_header(tmp_path / "bad_dims.gguf", _LING33, dims_override={tensor_name: bad_dims})
    report = _lint_json(capsys, path, expected=1)
    assert len(report["invalid_bailing3_csa_dims"]) == 1
    assert tensor_name in report["invalid_bailing3_csa_dims"][0]


def test_dflash_f32_gates_pass_and_optional_absent_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    full = write_synthetic_gguf(
        tmp_path / "dflash_ok.gguf",
        arch="dflash",
        tensors=[
            ("blk.0.attn_norm.weight", (256,), 0),
            ("blk.0.attn_q.weight", (256, 256), 12),
            ("blk.0.attn_gate.weight", (256, 16), 0),
            ("conf_proj.weight", (320, 1), 0),
            ("conf_proj.bias", (1,), 0),
        ],
    )
    ok_full = _lint_json(capsys, full, expected=0)
    assert not ok_full["non_f32_small_gates"]

    minimal = write_synthetic_gguf(
        tmp_path / "dflash_min.gguf",
        arch="dflash",
        tensors=[
            ("blk.0.attn_norm.weight", (256,), 0),
            ("blk.0.attn_q.weight", (256, 256), 12),
        ],
    )
    _lint_json(capsys, minimal, expected=0)


@pytest.mark.parametrize("tensor_name,dims,dtype", [
    ("blk.0.attn_gate.weight", (256, 16), 1),
    ("blk.0.attn_gate.weight", (256, 16), 14),
    ("conf_proj.weight", (320, 1), 1),
    ("conf_proj.weight", (320, 1), 8),
    ("conf_proj.bias", (1,), 30),
])
def test_dflash_non_f32_attn_gate_and_conf_proj_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tensor_name: str,
    dims: tuple[int, ...],
    dtype: int,
) -> None:
    path = write_synthetic_gguf(
        tmp_path / "dflash_bad.gguf",
        arch="dflash",
        tensors=[
            ("blk.0.attn_norm.weight", (256,), 0),
            (tensor_name, dims, dtype),
        ],
    )
    report = _lint_json(capsys, path, expected=1)
    assert report["non_f32_small_gates"] == [
        f"{tensor_name}={lgs.GGML_TYPE_NAMES[dtype]} (expected F32)"
    ]


def test_linter_file_is_pure_ascii_and_lf() -> None:
    for rel in ("scripts/lint_gguf_schema.py", "tests/test_gguf_schema_linter.py"):
        raw = (ROOT / rel).read_bytes()
        assert raw.isascii(), f"non-ASCII byte in {rel}"
        assert b"\r" not in raw, f"CR byte found in {rel}"
