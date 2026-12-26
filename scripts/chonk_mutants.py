import argparse
import ast
import difflib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


CRITICAL = re.compile(
    r"AeonsBudget|apply_free_floor|kWindowsFreeRamFloor|strict_1d_cells|"
    r"short_indexer_enabled|radix_eligible|bitmap_cols|will_spill_nvme"
)
CPP = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc"}
ASSERT_FAILURE = re.compile(r"\berror(?:\s*:\s*static assertion failed\b|\s+C2338\b)")
FLIPS = {"8": "4", "+": "-", "-": "+", "<=": "<", "<": "<=", ">=": ">", ">": ">=", "==": "!=", "!=": "==",
         "min": "max", "max": "min", "65536": "65537", "*": "/", "/": "*"}
TOKEN = re.compile(
    r"\b2048\s*\*\s*32\b|\b8(?=\s*\*\s*GiB\b)|\b65536\b|\b(?:min|max)\b(?=\s*\)?\s*[(<])|"
    r"[+-](?=\s*1\b)|<=|>=|==|!=|(?<![<])<(?!<)|(?<![>\-])>(?!>)|"
    r"(?<![*/])[*/](?![*/=])"
)


@dataclass(frozen=True)
class Mutant:
    path: str
    line: int
    before: str
    after: str
    critical: bool


def candidates(path, source, changed):
    lines = source.splitlines()
    critical = set()
    if path.endswith(".py"):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and CRITICAL.search(node.name):
                critical.update(range(node.lineno, node.end_lineno + 1))
    depth = 0
    active = False
    for number, line in enumerate(lines, 1):
        code = line.split(chr(35) if path.endswith(".py") else "//", 1)[0]
        if not path.endswith(".py"):
            if not active and CRITICAL.search(code) and ("(" in code or "{" in code) and ";" not in code:
                active = True
            if active:
                critical.add(number)
                depth += code.count("{") - code.count("}")
                if depth <= 0 and ("}" in code or ";" in code):
                    active = False
                    depth = 0
        if number not in changed or code.lstrip().startswith(("/*", "* ", "*/", chr(35))):
            continue
        masked = re.sub(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""",
                        lambda m: " " * len(m[0]), code)
        important = number in critical or bool(CRITICAL.search(code)) or path.endswith("aeons-budget.h")
        for match in TOKEN.finditer(masked):
            token = match[0]
            replace = "65537" if token.startswith("2048") else FLIPS[token]
            after = line[:match.start()] + replace + line[match.end():]
            yield Mutant(path, number, line, after, important)


def sample(mutations, seed):
    items = list(mutations)
    random.Random(seed).shuffle(items)
    seen = set()
    first, rest, normal = [], [], []
    for item in items:
        key = item.path, item.line
        if not item.critical:
            normal.append(item)
        elif key in seen:
            rest.append(item)
        else:
            first.append(item)
            seen.add(key)
    return first + rest + normal


def score(items, oracle, limit):
    required = {(m.path, m.line) for m in items if m.critical}
    valid = killed = critical_valid = critical_killed = invalid = 0
    for item in items:
        result = oracle(item)
        if result is None:
            invalid += 1
            continue
        valid += 1
        killed += result
        if item.critical:
            critical_valid += 1
            critical_killed += result
            required.discard((item.path, item.line))
        if valid == limit:
            break
    passed = valid > 0 and killed * 100 >= valid * 85 and critical_valid == critical_killed and not required
    return dict(valid=valid, invalid=invalid, killed=killed, survived=valid - killed,
                critical_valid=critical_valid, critical_killed=critical_killed,
                uncovered=sorted(required), passed=passed)


def snapshot(ref, dest):
    if Path(ref).is_dir():
        root = Path(ref).resolve()
        if dest.is_relative_to(root):
            raise ValueError("temporary copy would be inside the input")
        shutil.copytree(root, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "build"))
    else:
        with tempfile.TemporaryFile() as stream:
            subprocess.run(["git", "archive", "--format=zip", "--end-of-options", ref],
                           stdout=stream, check=True)
            with zipfile.ZipFile(stream) as archive:
                archive.extractall(dest)


def collect(base, head, lang, targets):
    suffixes = {".py"} if lang == "python" else CPP if lang == "cpp" else CPP | {".py"}
    paths = [head / name for name in targets] if targets else sorted(head.rglob("*"))
    for path in paths:
        if not path.resolve().is_relative_to(head) or ".." in path.parts:
            raise ValueError(f"invalid target {path}")
        if path.suffix not in suffixes or path.is_dir():
            continue
        name = path.relative_to(head).as_posix()
        source = path.read_text(encoding="utf-8")
        old = base / name
        before = old.read_text(encoding="utf-8") if old.exists() and not targets else ""
        if before == source:
            continue
        diff = difflib.SequenceMatcher(None, before.splitlines(), source.splitlines(), autojunk=False)
        changed = {n for op, _, _, start, end in diff.get_opcodes() if op != "equal"
                   for n in range(start + 1, end + 1)}
        yield from candidates(name, source, changed)


def run_command(cmd, *, cwd, timeout, capture_output=False):
    with subprocess.Popen(cmd, shell=True, cwd=cwd, start_new_session=os.name != "nt",
                          stdout=subprocess.PIPE if capture_output else sys.stderr,
                          stderr=subprocess.PIPE if capture_output else None,
                          text=True, errors="replace") as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill.exe", "/F", "/T", "/PID", str(process.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.kill()
            process.communicate()
            raise
        return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)


def execute(head, item, test_cmd, build_cmd, timeout_s: float = 30.0):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "tree"
        shutil.copytree(head, work)
        if item:
            path = work / item.path
            if not path.resolve().is_relative_to(work.resolve()):
                raise ValueError("mutation target escaped disposable copy")
            lines = path.read_bytes().decode().splitlines(keepends=True)
            line = lines[item.line - 1]
            if line.rstrip("\r\n") != item.before:
                raise ValueError(f"stale mutation at {item.path}:{item.line}")
            lines[item.line - 1] = item.after + line[len(item.before):]
            source = "".join(lines)
            if path.suffix == ".py":
                try:
                    compile(source, item.path, "exec")
                except SyntaxError:
                    return None
            path.write_bytes(source.encode())
        try:
            if build_cmd:
                build = run_command(build_cmd, cwd=work, timeout=timeout_s, capture_output=True)
                if build.returncode:
                    diagnostics = (build.stdout or "") + "\n" + (build.stderr or "")
                    print(diagnostics, file=sys.stderr)
                    if item and path.suffix in CPP and ASSERT_FAILURE.search(diagnostics):
                        return True
                    return None
            return run_command(test_cmd, cwd=work, timeout=timeout_s).returncode != 0
        except subprocess.TimeoutExpired:
            return True


def self_test():
    source = "bitmap_cols = 65536\nkWindowsFreeRamFloor = 8 * GiB"
    items = list(candidates("guard.py", source, {1, 2}))

    def oracle(item):
        values = {"GiB": 1 << 30}
        exec(item.after, values)
        return values.get("bitmap_cols", 65536) != 65536 or values.get("kWindowsFreeRamFloor", 8 << 30) != 8 << 30

    return score(items, oracle, 40)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--seed", type=lambda s: int(s, 0), default=0x20261225)
    parser.add_argument("--max-valid", type=int, default=40)
    parser.add_argument("--lang", choices=["cpp", "python", "both"], default="both")
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--test-cmd")
    parser.add_argument("--build-cmd")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be finite and positive")
    if args.self_test:
        report = self_test()
    else:
        if not args.base or not args.head or args.max_valid <= 0:
            parser.error("provide --base, --head and a positive --max-valid")
        with tempfile.TemporaryDirectory() as temp:
            base, head = (Path(temp).resolve() / name for name in ("base", "head"))
            snapshot(args.base, base)
            snapshot(args.head, head)
            items = sample(collect(base, head, args.lang, args.target), args.seed)
            if args.dry_run:
                print(json.dumps([asdict(m) for m in items[:args.max_valid]]))
                return 0
            if not items:
                print("No eligible mutations", file=sys.stderr)
            cpp = any(not m.path.endswith(".py") for m in items)
            if cpp and not args.build_cmd and not args.test_cmd:
                args.build_cmd = (
                    "cmake -S . -B build -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_BUILD_TESTS=ON "
                    "-DLLAMA_BUILD_COMMON=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release "
                    "&& cmake --build build --config Release"
                )
            if cpp and not args.test_cmd:
                args.test_cmd = 'ctest --test-dir build -C Release --no-tests=error -R "^test-chonk-"'
                if any(m.path.endswith(".py") for m in items):
                    args.test_cmd += " && python -m pytest -q"

            def run(item):
                return execute(head, item, args.test_cmd or "python -m pytest -q", args.build_cmd, args.timeout_s)
            if items and run(None) is not False:
                raise ValueError("unmutated build or tests failed")
            report = score(items, run, args.max_valid)
    print(json.dumps(report))
    return int(not report["passed"])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, SyntaxError, subprocess.CalledProcessError) as error:
        sys.exit(f"mutation check failed: {error}")
