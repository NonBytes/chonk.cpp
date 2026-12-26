import argparse
import hashlib
import json
import os
import random
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pack_cpk4 as pk

M = 1048576
SECTOR = 4096


def check(x):
    if not x:
        raise AssertionError("CPK4 invariant failed")


def u(n, a):
    return n + (-n % a)


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def sha(b):
    return hashlib.sha256(b).digest()


def fail(fn):
    try:
        fn()
    except (OSError, ValueError):
        return 1
    raise AssertionError("bad input accepted")


def fixture(root, count):
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261226)
    stacks = [[] for _ in range(count)]
    E = 3
    specs = [(6, 32, 32, ((2,576),(8,1088),(39,544))),
             (2, 96, 32, ((6,2112),(39,1632),(2,1728))),
             (11, 256, 256, ((17,18944),(21,28160),(12,36864))),
             (4, 2048, 1024, ((12,1179648),)*3)]
    stacks[0].append(("token_embd.weight", (32,8), 0, rng.randbytes(1024), None))
    for li, (layer, x, y, types) in enumerate(specs):
        for i in (2,0,1):
            role = ("gate", "up", "down")[i]
            typ, n = types[i]
            dims = (x,y,E) if i != 2 else (y,x,E)
            stacks[(li+i)%count].append((f"blk.{layer}.ffn_{role}_exps.weight", dims, typ,
                                          rng.randbytes(n*E), (layer, role, n)))
    stacks[-1].append(("blk.6.ffn_up_exps.scale", (E,), 0, rng.randbytes(4*E), None))
    oracle, paths = {}, []
    for si, tensors in enumerate(stacks):
        a = (32, 4096)[si]
        meta = [s("general.alignment")+struct.pack("<II",4,a),
                s("general.architecture")+struct.pack("<I",8)+s("llama"),
                s("llama.expert_count")+struct.pack("<II",4,E),
                s("llama.block_count")+struct.pack("<II",4,12),
                s("test.labels")+struct.pack("<IIQ",9,8,2)+s("a")+s("b")]
        if count > 1:
            meta += [s("split.no")+struct.pack("<IH",2,si), s("split.count")+struct.pack("<IH",2,count),
                     s("split.tensors.count")+struct.pack("<Ii",5,sum(map(len,stacks)))]
        buf = bytearray(struct.pack("<4sIQQ", b"GGUF",3,len(tensors),len(meta))+b"".join(meta))
        data, pending = bytearray(), []
        for ordinal, (name,dims,kind,raw,info) in enumerate(tensors):
            buf += s(name)+struct.pack("<I",len(dims))+struct.pack("<"+"Q"*len(dims),*dims)
            buf += struct.pack("<IQ",kind,len(data))
            if info:
                pending.append((ordinal,info,len(data),kind,dims,raw))
            data += raw
            data += bytes(-len(data)%a)
        buf += bytes(-len(buf)%a)
        for ordinal, (layer,role,n), off, kind, dims, raw in pending:
            oracle.setdefault(layer,[]).append((si,ordinal,kind,*dims,len(buf)+off,n,raw,role))
        p = root / f"s{si}.gguf"
        p.write_bytes(buf+data)
        paths.append(p)
    return paths, sorted(oracle.items(), key=lambda kv: [v[:2] for v in kv[1]])


def independent(paths, rows, pack):
    buf = pack.read_bytes()
    ns, nr, np, nb, nk, start, end = struct.unpack_from("<7Q",buf,24)
    check(buf[:24] == struct.pack("<8sIIII",b"CHONKPK4",1,0,4096,M))
    check((ns,nr,np,nb,end) == (len(paths),4,12,12,len(buf)))
    check(buf[144:4096] == bytes(4096-144))
    records = b"".join(struct.pack("<Q",p.stat().st_size)+sha(p.read_bytes()) for p in paths)
    check(buf[4096:4096+40*ns]==records and buf[80:112]==sha(records))
    check(buf[112:144]==sha(buf[:112]+bytes(32)+buf[144:start]))
    r0 = 4096+40*ns
    p0, b0 = r0+32*nr, r0+32*nr+64*np
    h0 = b0+32*nb
    check(start == u(h0+32*nk,4096) and buf[h0+32*nk:start] == bytes(start-h0-32*nk))
    want = bytearray(end-start)
    blob = chunk = useful = slices = 0
    offset = start
    for ri, (_, parts) in enumerate(rows):
        used = 0
        for j, (si,ordn,t,x,y,e,base,n,raw,_) in enumerate(parts):
            rel = u(used,256)
            check(struct.unpack_from("<4I6Q",buf,p0+64*(ri*3+j)) == (si,ordn,t,0,x,y,e,base,n,rel))
            check(paths[si].read_bytes()[base:base+len(raw)] == raw)
            used = rel+n
        width = u(used,4096)
        check(struct.unpack_from("<QIIQQ",buf,r0+32*ri)==(ri*3,3,3,blob,width))
        for expert in range(3):
            check(offset%4096 == width%4096 == 0)
            check(struct.unpack_from("<QQIIQ",buf,b0+32*blob)==(offset,chunk,u(width,M)//M,expert,ri))
            rel = 0
            for *_, n, raw, role in parts:
                rel = u(rel,256)
                lo = offset+rel
                target = raw[expert*n:(expert+1)*n]
                check(buf[lo:lo+n] == target)
                want[lo-start:lo-start+n] = target
                useful += n
                slices += 1
                rel += n
            for c in range(0,width,M):
                check(buf[h0+32*chunk:h0+32*(chunk+1)]==sha(buf[offset+c:offset+min(c+M,width)]))
                chunk += 1
            offset += width
            blob += 1
    check((offset,blob,chunk)==(end,nb,nk))
    diffs = 0
    for pos in range(0,len(want),4096):
        got, ref = buf[start+pos:start+pos+4096], want[pos:pos+4096]
        if got != ref:
            diffs += sum(a != b for a,b in zip(got,ref))
    check(diffs==0)
    return dict(experts=nb, projections=slices, useful_bytes=useful, data_sectors=len(want)//4096,
                index_sectors=start//4096, byte_diffs=diffs, chunks=nk, file_bytes=end)


def trial(root, count):
    paths, rows = fixture(root,count)
    before = [sha(p.read_bytes()) for p in paths]
    dest = root / "model.cpk4"
    other = root / "second.cpk4"
    plan = pk.run("plan",paths,dest)
    build = pk.run("build",paths,dest)
    check(build == pk.run("verify",paths,dest) == pk.run("build",paths,other))
    check(all(build[k]==v for k,v in plan.items()))
    buf = dest.read_bytes()
    check(buf==other.read_bytes())
    other.unlink()
    report = independent(paths,rows,dest)
    rejected = fail(lambda: pk.run("build",paths,dest)) + fail(lambda: pk.run("verify",paths,other))
    start, = struct.unpack_from("<Q",buf,64)
    bo = 4096+40*count+32*4+64*12
    big = next(struct.unpack_from("<Q",buf,bo+32*i)[0] for i in range(12)
               if struct.unpack_from("<I",buf,bo+32*i+16)[0] >= 4)
    def reject(b):
        other.write_bytes(b)
        return fail(lambda: pk.run("verify",paths,other))
    for pos in (0,8,12,24,80,112,144,4096,bo,start-1,big,big+M+7,big+3*M+3,len(buf)-1):
        bad = bytearray(buf)
        bad[pos] ^= 1
        rejected += reject(bad)
    for bad in (buf[:100],buf[:-1],buf+b"\0"):
        rejected += reject(bad)
    forged = bytearray(buf)
    forged[start] ^= 1
    h0 = bo+32*12
    forged[h0:h0+32] = sha(forged[start:start+4096])
    forged[112:144] = bytes(32)
    forged[112:144] = sha(forged[:start])
    rejected += reject(forged)
    other.unlink()
    if count==2:
        rejected += fail(lambda: pk.run("plan",paths[::-1],dest))
        rejected += fail(lambda: pk.run("plan",paths[:1],dest))
    original = paths[0].read_bytes()
    changed = bytearray(original)
    changed[rows[0][1][0][6]-1] ^= 1
    paths[0].write_bytes(changed)
    rejected += fail(lambda: pk.run("verify",paths,dest))
    paths[0].write_bytes(original)
    check(before == [sha(p.read_bytes()) for p in paths] and buf==dest.read_bytes())
    check(not list(root.glob("*.partial")))
    return dict(report, shards=count, rejections=rejected, index_id=build["index_id"])


def run_all(root):
    return [trial(root / str(n), n) for n in (1,2)]


def test_round_trip(tmp_path):
    run_all(tmp_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit",type=Path)
    args = parser.parse_args()
    if args.emit:
        args.emit.mkdir(parents=True,exist_ok=False)
        print(json.dumps(run_all(args.emit)))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(run_all(Path(tmp))))
