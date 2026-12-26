#!/usr/bin/env python3
"""Fast (<1s) GGUF header schema linter for chonk.cpp MoE packs.

Reads only GGUF v2/v3 metadata and tensor headers (never weight payloads), so
multi-shard 100+ GB packs lint in milliseconds with zero external dependencies.

Fail-closed invariants enforced:
  1. 0 missing ``exp_probs_b.bias`` tensors (rejects bare ``blk.N.exp_probs_b``
     and any MoE layer missing ``exp_probs_b.bias`` on bias-routed architectures).
  2. 0 non-F32 norms (``*_norm.weight``, ``*_norm.bias``, ``engram_lookup_norm*``).
  3. 0 non-F32 routers (``ffn_gate_inp*``, ``exp_probs_b*``, ``ffn_gate_inp_shexp*``).
  4. 0 non-F32 indexers (``*.indexer.*``, ``*.indexer_compressor_*``).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import sys
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
GGML_TYPE_F32 = 0

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
}

# GGUF scalar metadata value types -> struct format (None for variable-length types).
_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_SCALAR_FORMATS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_CAPTURED_META_SUFFIXES = (
    ".attention.indexer.key_length",
    ".attention.indexer.types",
    ".attention.head_count_kv",
    ".nextn_predict_layers",
)

# Architectures whose MoE router layers require blk.<N>.exp_probs_b.bias.
BIAS_ROUTED_ARCHS: frozenset[str] = frozenset({
    "bailingmoe3",
    "hy_v4_flash",
    "nemochonk",
    "deepseek2",
    "deepseek41",
    "glm4moe",
    "glm_loop",
    "glm_dsa",
})

_BLK_GATE_INP_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
_BLK_EXP_PROBS_BARE_RE = re.compile(r"^blk\.(\d+)\.exp_probs_b(_vl)?$")
_BLK_EXP_PROBS_BIAS_RE = re.compile(r"^blk\.(\d+)\.exp_probs_b\.bias$")

_NORM_RE = re.compile(
    r"(?:^|[._])norm(?:\.(?:weight|bias))?$|(?:^|\.)engram_lookup_norm(?:\.(?:weight|bias))?$"
)
_ROUTER_RE = re.compile(
    r"(?:^|\.)(?:ffn_gate_inp(?:_shexp)?\.(?:weight|bias)|exp_probs_b(?:_vl)?(?:\.bias)?)$"
)
_INDEXER_RE = re.compile(r"(?:^|\.)indexer(?:\.|_compressor_)")
_BLK_INDEXER_RE = re.compile(r"^(blk\.\d+)\.indexer(?:\.|_compressor_)")
_BLK_SMALL_GATE_RE = re.compile(r"blk\.\d+\.(?:ssm_beta|attn_gate)\.weight")
_DFLASH_SMALL_GATE_RE = re.compile(r"^(?:blk\.\d+\.attn_gate\.weight|conf_proj\.(?:weight|bias))$")
_BAILING3_CSA_REQUIRED_RANKS: dict[str, int] = {
    "indexer.attn_q_b.weight": 2,
    "indexer.attn_k.weight": 2,
    "indexer.k_norm.weight": 1,
    "indexer.k_norm.bias": 1,
    "indexer.proj.weight": 2,
    "indexer_compressor_gate.weight": 2,
    "indexer_compressor_ape.weight": 2,
    "attn_k_b.weight": 3,
    "attn_v_b.weight": 3,
}
_BAILING3_CSA_REQUIRED = tuple(_BAILING3_CSA_REQUIRED_RANKS)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int
    source: str

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.type_id, f"TYPE_{self.type_id}")


@dataclass(frozen=True)
class GgufHeader:
    path: str
    version: int
    arch: str | None
    n_tensors: int
    tensors: tuple[TensorInfo, ...]
    metadata: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True)
class LintReport:
    files: tuple[str, ...]
    arch: str | None
    total_tensors: int
    missing_exp_probs_b_bias: tuple[str, ...]
    bare_exp_probs_b: tuple[str, ...]
    non_f32_norms: tuple[str, ...]
    non_f32_routers: tuple[str, ...]
    non_f32_indexers: tuple[str, ...]
    non_f32_small_gates: tuple[str, ...]
    incomplete_bailing3_csa_layers: tuple[str, ...]
    conflicting_archs: tuple[str, ...] = ()
    duplicate_tensors: tuple[str, ...] = ()
    invalid_bailing3_csa_dims: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (
            self.conflicting_archs
            or self.duplicate_tensors
            or self.missing_exp_probs_b_bias
            or self.bare_exp_probs_b
            or self.non_f32_norms
            or self.non_f32_routers
            or self.non_f32_indexers
            or self.non_f32_small_gates
            or self.incomplete_bailing3_csa_layers
            or self.invalid_bailing3_csa_dims
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "arch": self.arch,
            "files": list(self.files),
            "total_tensors": self.total_tensors,
            "conflicting_archs": list(self.conflicting_archs),
            "duplicate_tensors": list(self.duplicate_tensors),
            "missing_exp_probs_b_bias": list(self.missing_exp_probs_b_bias),
            "bare_exp_probs_b": list(self.bare_exp_probs_b),
            "non_f32_norms": list(self.non_f32_norms),
            "non_f32_routers": list(self.non_f32_routers),
            "non_f32_indexers": list(self.non_f32_indexers),
            "non_f32_small_gates": list(self.non_f32_small_gates),
            "incomplete_bailing3_csa_layers": list(self.incomplete_bailing3_csa_layers),
            "invalid_bailing3_csa_dims": list(self.invalid_bailing3_csa_dims),
        }


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise ValueError(f"truncated GGUF header: expected {n} bytes, got {len(data)}")
    return data


def _read_u32(fp: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(fp, 4))[0]


def _read_u64(fp: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(fp, 8))[0]


def _read_string(fp: BinaryIO) -> str:
    length = _read_u64(fp)
    if length > 16 * 1024 * 1024:
        raise ValueError(f"unreasonable GGUF string length: {length}")
    return _read_exact(fp, length).decode("utf-8", errors="replace")


def _read_value(fp: BinaryIO, val_type: int) -> object:
    if val_type in _SCALAR_FORMATS:
        return struct.unpack(_SCALAR_FORMATS[val_type], _read_exact(fp, _SCALAR_SIZES[val_type]))[0]
    if val_type == _GGUF_TYPE_STRING:
        return _read_string(fp)
    if val_type == _GGUF_TYPE_ARRAY:
        elem_type = _read_u32(fp)
        count = _read_u64(fp)
        if count > 65536:
            raise ValueError(f"unreasonable GGUF array length: {count}")
        return tuple(_read_value(fp, elem_type) for _ in range(count))
    raise ValueError(f"unknown GGUF metadata value type: {val_type}")


def _skip_value(fp: BinaryIO, val_type: int) -> None:
    if val_type in _SCALAR_SIZES:
        fp.seek(_SCALAR_SIZES[val_type], 1)
        return
    if val_type == _GGUF_TYPE_STRING:
        length = _read_u64(fp)
        fp.seek(length, 1)
        return
    if val_type == _GGUF_TYPE_ARRAY:
        elem_type = _read_u32(fp)
        count = _read_u64(fp)
        if elem_type in _SCALAR_SIZES:
            fp.seek(_SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _skip_value(fp, elem_type)
        return
    raise ValueError(f"unknown GGUF metadata value type: {val_type}")


def read_gguf_header(path: Path) -> GgufHeader:
    """Read GGUF v2/v3 metadata and tensor headers without reading weight payloads."""
    with path.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r} (expected b'GGUF')")
        version = _read_u32(fp)
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version} (expected 2 or 3)")
        n_tensors = _read_u64(fp)
        n_kv = _read_u64(fp)

        arch: str | None = None
        captured_meta: list[tuple[str, object]] = []
        for _ in range(n_kv):
            key = _read_string(fp)
            val_type = _read_u32(fp)
            if key == "general.architecture" and val_type == _GGUF_TYPE_STRING:
                arch = _read_string(fp)
            elif key.endswith(_CAPTURED_META_SUFFIXES):
                captured_meta.append((key, _read_value(fp, val_type)))
            else:
                _skip_value(fp, val_type)

        tensors: list[TensorInfo] = []
        for _ in range(n_tensors):
            name = _read_string(fp)
            n_dims = _read_u32(fp)
            dims = tuple(_read_u64(fp) for _ in range(n_dims))
            type_id = _read_u32(fp)
            offset = _read_u64(fp)
            tensors.append(TensorInfo(name=name, dims=dims, type_id=type_id, offset=offset, source=path.name))

    return GgufHeader(
        path=str(path),
        version=version,
        arch=arch,
        n_tensors=n_tensors,
        tensors=tuple(tensors),
        metadata=tuple(captured_meta),
    )


def classify_f32_requirement(name: str) -> str | None:
    """Return 'norm', 'router', 'indexer', or None if the tensor may be quantized."""
    if _INDEXER_RE.search(name):
        return "indexer"
    if _ROUTER_RE.search(name):
        return "router"
    if _NORM_RE.search(name):
        return "norm"
    return None


def lint_gguf_paths(paths: list[Path], *, require_bias: bool | None = None) -> LintReport:
    """Lint one or more GGUF shards as a unified model header."""
    if not paths:
        raise ValueError("at least one GGUF path is required")

    headers = [read_gguf_header(p) for p in paths]
    arch: str | None = None
    arch_sources: dict[str, list[str]] = {}
    all_tensors: list[TensorInfo] = []
    meta: dict[str, object] = {}
    for hdr in headers:
        if hdr.arch:
            if arch is None:
                arch = hdr.arch
            arch_sources.setdefault(hdr.arch, []).append(Path(hdr.path).name)
        all_tensors.extend(hdr.tensors)
        for k, v in hdr.metadata:
            meta[k] = v
    conflicting_archs = (
        tuple(f"{a} ({', '.join(srcs)})" for a, srcs in sorted(arch_sources.items()))
        if len(arch_sources) > 1
        else ()
    )

    tensors_by_name: dict[str, list[TensorInfo]] = {}
    for t in all_tensors:
        tensors_by_name.setdefault(t.name, []).append(t)
    duplicate_tensors = tuple(
        f"{name} ({len(items)}x: {', '.join(item.source for item in items)})"
        for name, items in sorted(tensors_by_name.items())
        if len(items) > 1
    )

    norm_arch = arch.replace("-", "_") if arch else ""
    bare_exp_probs_b: list[str] = []
    non_f32_norms: list[str] = []
    non_f32_routers: list[str] = []
    non_f32_indexers: list[str] = []
    non_f32_small_gates: list[str] = []
    csa_layers: set[str] = set()

    gate_inp_layers: set[int] = set()
    bias_layers: set[int] = set()
    any_exp_probs_b = False

    for t in all_tensors:
        m_gate = _BLK_GATE_INP_RE.match(t.name)
        if m_gate:
            gate_inp_layers.add(int(m_gate.group(1)))

        m_bare = _BLK_EXP_PROBS_BARE_RE.match(t.name)
        if m_bare:
            any_exp_probs_b = True
            bare_exp_probs_b.append(f"{t.name} ({t.type_name}, missing .bias suffix)")

        m_bias = _BLK_EXP_PROBS_BIAS_RE.match(t.name)
        if m_bias:
            any_exp_probs_b = True
            bias_layers.add(int(m_bias.group(1)))

        cat = classify_f32_requirement(t.name)
        if norm_arch == "bailingmoe3":
            if cat == "indexer" and (match := _BLK_INDEXER_RE.match(t.name)):
                csa_layers.add(match.group(1))
            elif _BLK_SMALL_GATE_RE.fullmatch(t.name):
                cat = "small_gate"
        elif norm_arch == "dflash":
            if _DFLASH_SMALL_GATE_RE.fullmatch(t.name):
                cat = "small_gate"
        if cat is not None and t.type_id != GGML_TYPE_F32:
            entry = f"{t.name}={t.type_name} (expected F32)"
            if cat == "norm":
                non_f32_norms.append(entry)
            elif cat == "router":
                non_f32_routers.append(entry)
            elif cat == "indexer":
                non_f32_indexers.append(entry)
            elif cat == "small_gate":
                non_f32_small_gates.append(entry)

    incomplete_bailing3_csa_layers: list[str] = []
    if norm_arch == "bailingmoe3" and arch:
        idx_key_len = meta.get(f"{arch}.attention.indexer.key_length")
        if isinstance(idx_key_len, int) and not isinstance(idx_key_len, bool) and idx_key_len > 0:
            idx_types = meta.get(f"{arch}.attention.indexer.types")
            if isinstance(idx_types, tuple):
                for layer_idx, enabled in enumerate(idx_types):
                    if bool(enabled):
                        csa_layers.add(f"blk.{layer_idx}")
            else:
                raw_nextn = meta.get(f"{arch}.nextn_predict_layers", 0)
                n_nextn = raw_nextn if isinstance(raw_nextn, int) and not isinstance(raw_nextn, bool) and raw_nextn > 0 else 0
                kv_counts = meta.get(f"{arch}.attention.head_count_kv")
                if isinstance(kv_counts, tuple):
                    trunk_len = max(0, len(kv_counts) - n_nextn)
                    for layer_idx, count in enumerate(kv_counts[:trunk_len]):
                        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                            csa_layers.add(f"blk.{layer_idx}")
                elif isinstance(kv_counts, int) and not isinstance(kv_counts, bool) and kv_counts > 0:
                    blk_indices = sorted({
                        int(m_blk.group(1))
                        for t in all_tensors
                        if (m_blk := re.match(r"^blk\.(\d+)\.", t.name))
                    })
                    trunk_indices = blk_indices[:-n_nextn] if n_nextn > 0 else blk_indices
                    for layer_idx in trunk_indices:
                        csa_layers.add(f"blk.{layer_idx}")
            if not csa_layers:
                incomplete_bailing3_csa_layers.append(
                    f"{arch}.attention.indexer.key_length={idx_key_len} declares CSA but no CSA layers were found"
                )
    invalid_bailing3_csa_dims: list[str] = []
    if csa_layers:
        names = set(tensors_by_name)
        for layer in sorted(csa_layers, key=lambda x: int(x.split(".")[1])):
            required = {f"{layer}.{suffix}" for suffix in _BAILING3_CSA_REQUIRED}
            missing = sorted(required - names)
            if missing:
                incomplete_bailing3_csa_layers.append(f"{layer} missing {', '.join(missing)}")
            for suffix, expected_rank in _BAILING3_CSA_REQUIRED_RANKS.items():
                for t in tensors_by_name.get(f"{layer}.{suffix}", ()):
                    if len(t.dims) != expected_rank or any(d <= 1 for d in t.dims):
                        invalid_bailing3_csa_dims.append(
                            f"{t.name}={t.dims} (expected {expected_rank}D with all dims > 1)"
                        )

    check_bias = require_bias if require_bias is not None else (norm_arch in BIAS_ROUTED_ARCHS or any_exp_probs_b)
    missing_bias: list[str] = []
    if check_bias and gate_inp_layers:
        for layer_idx in sorted(gate_inp_layers - bias_layers):
            missing_bias.append(f"blk.{layer_idx}.exp_probs_b.bias")

    return LintReport(
        files=tuple(str(p) for p in paths),
        arch=arch,
        total_tensors=len(all_tensors),
        missing_exp_probs_b_bias=tuple(missing_bias),
        bare_exp_probs_b=tuple(sorted(bare_exp_probs_b)),
        non_f32_norms=tuple(sorted(non_f32_norms)),
        non_f32_routers=tuple(sorted(non_f32_routers)),
        non_f32_indexers=tuple(sorted(non_f32_indexers)),
        non_f32_small_gates=tuple(sorted(non_f32_small_gates)),
        incomplete_bailing3_csa_layers=tuple(incomplete_bailing3_csa_layers),
        conflicting_archs=conflicting_archs,
        duplicate_tensors=duplicate_tensors,
        invalid_bailing3_csa_dims=tuple(sorted(invalid_bailing3_csa_dims)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fast GGUF header schema linter (0 missing exp_probs_b.bias, 0 non-F32 norms/routers/indexers)."
    )
    parser.add_argument("files", nargs="+", type=Path, help="GGUF file(s) or all shards of one model")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON report")
    parser.add_argument(
        "--require-bias",
        action="store_true",
        help="Require blk.<N>.exp_probs_b.bias for every MoE layer regardless of architecture",
    )
    args = parser.parse_args(argv)

    try:
        report = lint_gguf_paths(args.files, require_bias=True if args.require_bias else None)
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"FAIL: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(
            f"{status}: arch={report.arch or 'unknown'} tensors={report.total_tensors} "
            f"conflicting_archs={len(report.conflicting_archs)} "
            f"duplicate_tensors={len(report.duplicate_tensors)} "
            f"missing_bias={len(report.missing_exp_probs_b_bias)} "
            f"bare_bias={len(report.bare_exp_probs_b)} "
            f"non_f32_norms={len(report.non_f32_norms)} "
            f"non_f32_routers={len(report.non_f32_routers)} "
            f"non_f32_indexers={len(report.non_f32_indexers)} "
            f"non_f32_small_gates={len(report.non_f32_small_gates)} "
            f"incomplete_bailing3_csa_layers={len(report.incomplete_bailing3_csa_layers)} "
            f"invalid_bailing3_csa_dims={len(report.invalid_bailing3_csa_dims)}"
        )
        for label, items in (
            ("conflicting architectures", report.conflicting_archs),
            ("duplicate tensors", report.duplicate_tensors),
            ("missing exp_probs_b.bias", report.missing_exp_probs_b_bias),
            ("bare exp_probs_b", report.bare_exp_probs_b),
            ("non-F32 norms", report.non_f32_norms),
            ("non-F32 routers", report.non_f32_routers),
            ("non-F32 indexers", report.non_f32_indexers),
            ("non-F32 small gates", report.non_f32_small_gates),
            ("incomplete bailingmoe3 CSA layers", report.incomplete_bailing3_csa_layers),
            ("invalid bailingmoe3 CSA dims", report.invalid_bailing3_csa_dims),
        ):
            if items:
                preview = ", ".join(items[:8])
                suffix = f" (+{len(items) - 8} more)" if len(items) > 8 else ""
                print(f"  - {label}: {preview}{suffix}", file=sys.stderr)

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
