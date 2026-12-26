import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

A, C = 4096, 1 << 20
MAX_INDEX = 256 * C
U64 = (1 << 64) - 1
HEAD = struct.Struct("<8s4I7Q32s32s")
SHARD = struct.Struct("<Q32s")
ROW = struct.Struct("<QIIQQ")
PART = struct.Struct("<4I6Q")
BLOB = struct.Struct("<QQIIQ")
ROLE = re.compile(r"blk\.(0|[1-9][0-9]*)\.ffn_(gate|up|down)_exps\.weight")
BLOCK = {
    0:(1,4), 1:(1,2), 2:(32,18), 3:(32,20), 6:(32,22), 7:(32,24),
    8:(32,34), 9:(32,36), 10:(256,84), 11:(256,110), 12:(256,144),
    13:(256,176), 14:(256,210), 15:(256,292), 16:(256,66), 17:(256,74),
    18:(256,98), 19:(256,50), 20:(32,18), 21:(256,110), 22:(256,82),
    23:(256,136), 24:(1,1), 25:(1,2), 26:(1,4), 27:(1,8), 28:(1,8),
    29:(256,56), 30:(1,2), 34:(256,54), 35:(256,66), 39:(32,17),
    40:(64,36), 41:(128,18), 42:(64,18), 43:(1,1), 143:(128,28)
}
SCALAR = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def align(n, a):
    return (n + a - 1) // a * a


def digest(data):
    return hashlib.sha256(data).digest()


def size(f):
    return os.fstat(f.fileno()).st_size


def take(f, n):
    data = f.read(n)
    require(len(data) == n, "short read")
    return data


def unpack(f, fmt):
    return struct.unpack("<" + fmt, take(f, struct.calcsize("<" + fmt)))


def string(f):
    n, = unpack(f, "Q")
    require(n < 1 << 20, "oversize key or name")
    return take(f, n).decode("utf-8")


def skip(f, n, end):
    require(n <= end - f.tell(), "truncated metadata")
    f.seek(n, 1)


def value(f, t, end):
    if t in SCALAR:
        return unpack(f, SCALAR[t])[0]
    if t == 8:
        skip(f, unpack(f, "Q")[0], end)
        return None
    require(t == 9, "unknown metadata type")
    kind, count = unpack(f, "IQ")
    require(count <= 1 << 30, "oversize array")
    if kind == 8:
        require(count <= (end - f.tell()) // 8, "short string array")
        for _ in range(count):
            skip(f, unpack(f, "Q")[0], end)
    else:
        require(kind in SCALAR, "unsupported array type")
        skip(f, count * struct.calcsize("<" + SCALAR[kind]), end)
    return None


@dataclass(frozen=True)
class Part:
    shard: int
    ordinal: int
    kind: int
    x: int
    y: int
    experts: int
    base: int
    stride: int


@dataclass(frozen=True)
class Row:
    layer: int
    parts: tuple
    experts: int
    width: int


def scan(files):
    groups, seen, declared, total = {}, set(), set(), 0
    require(0 < len(files) < 65536, "shard count")
    for si, f in enumerate(files):
        f.seek(0)
        end = size(f)
        magic, ver, nt, nk = unpack(f, "4sIQQ")
        require(magic == b"GGUF" and ver == 3, "requires LE GGUF v3")
        require(nt <= min(end // 24, 1 << 20) and nk <= min(end // 12, 1 << 20), "counts")
        kv = {}
        for _ in range(nk):
            key = string(f)
            require(key not in kv, "duplicate metadata")
            t, = unpack(f, "I")
            kv[key] = t, value(f, t, end)
        at, a = kv.get("general.alignment", (4, 32))
        require(at == 4 and a and not a & (a - 1), "bad GGUF alignment")
        if len(files) > 1 or any(k.startswith("split.") for k in kv):
            require(kv.get("split.no") == (2, si) and
                    kv.get("split.count") == (2, len(files)), "incomplete or reordered shards")
            t, num = kv.get("split.tensors.count", (None, None))
            require(t == 5 and num > 0, "bad split total")
            declared.add(num)
        total += nt
        offsets, pending = 0, []
        for ordinal in range(nt):
            name = string(f)
            require(name and "\0" not in name and name not in seen, "duplicate or invalid tensor")
            seen.add(name)
            rank, = unpack(f, "I")
            require(1 <= rank <= 4, "bad rank")
            dims = unpack(f, "Q" * rank)
            t, off = unpack(f, "IQ")
            require(t in BLOCK and off == offsets and min(dims) > 0, "unsupported type or bad tensor extent")
            block, width = BLOCK[t]
            require(dims[0] % block == 0, "partial quant block")
            n = math.prod(dims) // block * width
            require(n <= end - offsets, "GGUF tensor out of bounds")
            offsets += align(n, a)
            m = ROLE.fullmatch(name)
            if m:
                require(rank in (3, 4) and (rank == 3 or dims[3] == 1), "bad stack rank")
                x, y, e = dims[:3]
                layer = int(m[1])
                require(layer < 1 << 31 and e < 1 << 31, "runtime ID overflow")
                pending.append((layer, m[2], ordinal, t, x, y, e, off, n // e))
        start = align(f.tell(), a) if nt else f.tell()
        require(start + offsets <= end, "truncated GGUF data")
        for layer, role, ordinal, t, x, y, e, off, stride in pending:
            groups.setdefault(layer, {})[role] = Part(si, ordinal, t, x, y, e, start + off, stride)
    require(not declared or declared == {total}, "split inventory mismatch")
    rows = []
    for layer, roles in groups.items():
        if set(roles) != {"gate", "up", "down"}:
            continue
        g, u, d = (roles[k] for k in ("gate", "up", "down"))
        require((g.x, g.y, g.experts) == (u.x, u.y, u.experts) == (d.y, d.x, d.experts), "incompatible triple")
        relative, parts = 0, []
        for p in sorted(roles.values(), key=lambda p: (p.shard, p.ordinal)):
            relative = align(relative, 256)
            parts.append((p, relative))
            relative += p.stride
        rows.append(Row(layer, tuple(parts), g.experts, align(relative, A)))
    require(rows, "no complete routed triples")
    return sorted(rows, key=lambda row: [(p.shard, p.ordinal) for p, _ in row.parts])


def sources(files):
    records = bytearray()
    for f in files:
        f.seek(0)
        n = size(f)
        h = hashlib.sha256()
        for pos in range(0, n, 8*C):
            h.update(take(f, min(8*C, n - pos)))
        require(size(f) == n, "source length changed")
        records += SHARD.pack(n, h.digest())
    return records


def layout(files, rows):
    s, r = len(files), len(rows)
    n = sum(row.experts for row in rows)
    k = sum(row.experts * ((row.width+C-1)//C) for row in rows)
    hashes = A + 40*s + 32*r + 64*3*r + 32*n
    start = align(hashes + 32*k, A)
    end = start + sum(row.width * row.experts for row in rows)
    require(start <= MAX_INDEX and end <= (U64 >> 1) and
            all((row.width+C-1)//C < 1 << 32 for row in rows), "index or offset limit")
    return (s, r, 3*r, n, k, start, end), hashes


def chunks(files, row, e):
    for c in range(0, row.width, C):
        data = bytearray(min(C, row.width - c))
        for p, rel in row.parts:
            lo, hi = max(c, rel), min(c + len(data), rel + p.stride)
            if lo < hi:
                f = files[p.shard]
                f.seek(p.base + e*p.stride + lo - rel)
                data[lo-c:hi-c] = take(f, hi-lo)
        yield data


def process(files, rows, records, pack, write):
    counts, hashes = layout(files, rows)
    s, r, _, _, _, start, end = counts
    idx = bytearray(start)
    HEAD.pack_into(idx, 0, b"CHONKPK4", 1, 0, A, C, *counts, digest(records), bytes(32))
    idx[A:A+len(records)] = records
    ro = A + 40*s
    co, bo = ro + 32*r, ro + 32*r + 64*3*r
    if not write:
        require(size(pack) == end, "wrong companion length")
    pack.seek(start)
    b = k = 0
    for ri, row in enumerate(rows):
        ROW.pack_into(idx, ro+32*ri, 3*ri, 3, row.experts, b, row.width)
        for j, (p, rel) in enumerate(row.parts):
            PART.pack_into(idx, co+64*(ri*3+j), p.shard, p.ordinal, p.kind, 0,
                           p.x, p.y, p.experts, p.base, p.stride, rel)
        for e in range(row.experts):
            BLOB.pack_into(idx, bo+32*b, pack.tell(), k, (row.width+C-1)//C, e, ri)
            for data in chunks(files, row, e):
                if write:
                    require(pack.write(data) == len(data), "short write")
                else:
                    require(take(pack, len(data)) == data, f"data mismatch layer={row.layer} expert={e} chunk={k}")
                idx[hashes+32*k:hashes+32*k+32] = digest(data)
                k += 1
            b += 1
    require(pack.tell() == end and (b, k) == counts[3:5], "internal accounting")
    idx[112:144] = digest(idx)
    pack.seek(0)
    if write:
        require(pack.write(idx) == start, "short index write")
        pack.flush()
        os.fsync(pack.fileno())
    else:
        for pos in range(0, start, C):
            require(take(pack, min(C, start-pos)) == idx[pos:pos+C], "noncanonical index or digest")
        require(size(pack) == end, "pack changed")
    return idx[112:144].hex()


def run(mode, paths, output):
    require(mode in ("plan", "build", "verify"), "invalid operation")
    with ExitStack() as stack:
        files = [stack.enter_context(open(p, "rb")) for p in paths]
        records = sources(files) if mode != "plan" else None
        rows = scan(files)
        counts, _ = layout(files, rows)
        result = dict(zip(("shards","rows","parts","experts","chunks","data_offset","file_bytes"), counts))
        result["max_blob"] = max(r.width for r in rows)
        result["useful_bytes"] = sum(r.experts*sum(p.stride for p,_ in r.parts) for r in rows)
        if mode == "plan":
            return result
        dest = Path(output)
        require(dest.suffix == ".cpk4", "expected .cpk4")
        result["source_id"] = digest(records).hex()
        def recheck():
            require(sources(files) == records, "GGUF changed during operation")
            for path, f in zip(paths, files):
                require(os.path.samestat(os.stat(path), os.fstat(f.fileno())), "replaced GGUF")
        if mode == "verify":
            with dest.open("rb") as f:
                result["index_id"] = process(files, rows, records, f, False)
            recheck()
            return result
        require(not os.path.lexists(dest), "destination exists")
        require(shutil.disk_usage(dest.parent).free >= counts[-1], "insufficient space")
        fd, tmp = tempfile.mkstemp(prefix=".cpk4-", suffix=".partial", dir=dest.parent)
        try:
            with os.fdopen(fd, "w+b") as f:
                key = process(files, rows, records, f, True)
            with open(tmp, "rb") as f:
                require(key == process(files, rows, records, f, False), "verification failed")
            recheck()
            os.link(tmp, dest)
            result["index_id"] = key
        finally:
            os.unlink(tmp)
        return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("plan", "build", "verify"))
    ap.add_argument("-m", "--model", nargs="+", required=True)
    ap.add_argument("-o", "--output")
    args = ap.parse_args()
    try:
        print(json.dumps(run(args.mode, args.model, args.output or args.model[0] + ".cpk4"), sort_keys=True))
    except (ValueError, OSError, OverflowError, struct.error) as exc:
        sys.exit(f"cpk4: {exc}")
