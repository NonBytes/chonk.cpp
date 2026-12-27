import argparse
import ast
import difflib
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REGISTRY = "src/chonk/chonk-env-registry.inc"
TURBO = "ggml/include/ggml-chonk-turbo.h"
KEY = re.compile(r"(?:CHONK_|LLAMA_CHONK_|LLAMA_NEMOCHONK_|LLAMA_MOE_)[A-Z0-9_]+")
QUOTED = r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\''
CPP_TOKENS = re.compile(r'R"([^\s()\\]{0,16})\((.*?)\)\1"|' + QUOTED + r'|//[^\n]*|/\*.*?(?:\*/|\Z)', re.S)
PY_TOKENS = re.compile(QUOTED + r'|\x23[^\n]*', re.S)
TRUTHY = r'(?:true|True|1|"1")'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact(actual, expected, label):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    require(not missing and not extra, f"{label}: missing {missing}, unexpected {extra}")


@dataclass
class File:
    added: bool
    text: str
    edits: list


def parse_patch(data):
    require(data.startswith("diff --git ") and "\r" not in data, "expected a plain LF git patch")
    files = {}
    for block in re.split(r"(?m)^diff --git ", data)[1:]:
        lines = block.rstrip("\n").split("\n")
        header = re.fullmatch(r"a/([\w./+-]+) b/\1", lines[0])
        require(header, f"renamed or malformed path: {lines[0]}")
        path = header[1]
        require(not {"", ".", ".."}.intersection(path.split("/")), f"unsafe path: {path}")
        require(path not in files, f"duplicate path: {path}")
        require(not any(s.startswith(("GIT binary patch", "Binary files ", "rename ", "copy ",
                                      "old mode ", "new mode ", "deleted file mode ")) for s in lines),
                f"binary, rename, deletion or mode change: {path}")
        i = 1
        added = lines[i].startswith("new file mode ")
        if added:
            require(lines[i] in ("new file mode 100644", "new file mode 100755"), f"invalid mode: {path}")
            i += 1
        if lines[i].startswith("index "):
            i += 1
        old = "/dev/null" if added else "a/" + path
        require(lines[i:i + 2] == ["--- " + old, "+++ b/" + path], f"invalid diff headers: {path}")
        text, edits = [], []
        left = right = 0
        for line in lines[i + 2:]:
            if line.startswith("@@ "):
                h = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
                require(h and left == right == 0, f"invalid hunk: {path}")
                left, right = int(h[2] or 1), int(h[4] or 1)
                pos = int(h[1]) - int(left > 0)
                require(not added or (left == 0 and pos == 0 and int(h[3]) == len(text) + 1),
                        f"invalid new-file hunk: {path}")
            elif line == r"\ No newline at end of file":
                continue
            else:
                require(line and line[0] in " +-" and (left or right), f"unexpected patch line: {path}")
                if line[0] != " ":
                    edits.append((pos, line))
                if line[0] != "-":
                    text.append(line[1:])
                    right -= 1
                if line[0] != "+":
                    left -= 1
                    pos += 1
        require(edits and left == right == 0, f"incomplete hunk: {path}")
        files[path] = File(added, "\n".join(text), edits)
    return files


def upstream_paths(manifest, slots):
    paths = manifest["upstream_allowlist"].copy()
    for slot in slots:
        paths.extend(slot.get("added_upstream_paths", []))
    require(len(paths) == len(set(paths)), "duplicate upstream path")
    return paths


def inventory(files, manifest, slots):
    exact({p for p, f in files.items() if not f.added}, upstream_paths(manifest, slots), "upstream paths")
    added = {p for p, f in files.items() if f.added}
    for path in added:
        require(path.startswith(tuple(manifest["new_file_prefixes"])), f"unapproved new file: {path}")
    count = slots[-1]["running_added_count"] if slots else manifest["baseline_added_count"]
    require(len(added) == count, f"added count {len(added)}, expected {count}")
    expected = set(manifest["baseline_added_paths"])
    for slot in slots:
        expected.update(slot["added_engine_files"])
    exact(added, expected, "added paths")


def check_budget(stats, slot):
    extra = sorted(stats.keys() - set(slot["allowed_upstream_paths"]))
    adds = sum(a for a, _ in stats.values())
    dels = sum(d for _, d in stats.values())
    require(not extra and len(stats) <= slot["max_upstream_files"] and
            adds <= slot["max_upstream_add"] and dels <= slot["max_upstream_del"],
            f"slot {slot['slot']} upstream budget exceeded: {len(stats)} files +{adds}/-{dels}, "
            f"disallowed {extra}")
    if "upstream_file_budgets" in slot:
        for path, (added, deleted) in stats.items():
            limit = slot["upstream_file_budgets"].get(path)
            require(limit is not None and added <= limit["add"] and deleted <= limit["del"],
                    f"slot {slot['slot']} upstream budget exceeded for {path}: +{added}/-{deleted}")


def apply_edits(base_lines, edits):
    out = []
    cur = 0
    for pos, line in edits:
        if pos > cur:
            out.extend(base_lines[cur:pos])
            cur = pos
        if line[0] == "-":
            require(cur < len(base_lines) and base_lines[cur] == line[1:], f"base mismatch at {cur}")
            cur += 1
        else:
            out.append(line[1:])
    out.extend(base_lines[cur:])
    return out


def patch_stats(before, after, paths, base_repo=None, base_commit=None):
    stats = {}
    for path in paths:
        old = before[path].edits if path in before else []
        new = after[path].edits
        if old == new:
            continue
        if base_repo is not None and base_commit:
            base_text = git("show", f"{base_commit}:{path}", cwd=base_repo)
            base_lines = base_text.removesuffix("\n").split("\n") if base_text else []
            a_lines = apply_edits(base_lines, old)
            b_lines = apply_edits(base_lines, new)
            if a_lines == b_lines:
                continue
            changes = difflib.SequenceMatcher(None, a_lines, b_lines, autojunk=False)
            adds = dels = 0
            for op, a, b, c, d in changes.get_opcodes():
                if op == "equal":
                    continue
                dels += b - a
                adds += d - c
            stats[path] = adds, dels
            continue
        changes = difflib.SequenceMatcher(None, old, new, autojunk=False)
        adds = dels = 0
        for op, a, b, c, d in changes.get_opcodes():
            if op == "equal":
                continue
            inserted = sum(line.startswith("-") for _, line in old[a:b])
            inserted += sum(line.startswith("+") for _, line in new[c:d])
            adds += inserted
            dels += b - a + d - c - inserted
        stats[path] = adds, dels
    return stats


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, encoding="utf-8")


def engine(ref, pin, cwd=None):
    if Path(ref).is_dir():
        root = Path(ref)
        require((root / ".git").exists(), f"expected an engine git worktree: {ref}")
        files = parse_patch(git("diff", "--no-renames", "--no-ext-diff", pin, "--", cwd=root))
        extra = git("ls-files", "--others", "--exclude-standard", "-z", cwd=root)
        extra += git("ls-files", "--others", "-z", "--", "tests/chonk/", cwd=root)
        for path in sorted(set(extra.split("\0")) - {""}):
            source = root / path
            require(not source.is_symlink(), f"symlink: {path}")
            files[path] = File(True, source.read_text(encoding="utf-8"), [])
        return files
    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}", cwd=cwd).strip()
    return parse_patch(git("diff", "--no-renames", "--no-ext-diff", pin, commit, "--", cwd=cwd))


def directory_pair(base, head, manifest, slots):
    paths = set(upstream_paths(manifest, slots))
    existing = set(manifest["baseline_added_paths"])
    for slot in slots[:-1]:
        existing.update(slot["added_engine_files"])

    def read(root):
        files = {}
        for item in root.rglob("*"):
            require(not item.is_symlink(), f"symlink: {item}")
            if item.is_file():
                files[item.relative_to(root).as_posix()] = item
        return files

    old, new = read(Path(base)), read(Path(head))
    require((paths | existing) <= old.keys(), "incomplete base directory")
    exact(new.keys() - old.keys(), slots[-1]["added_engine_files"], "directory additions")
    require(not old.keys() - new.keys(), "deleted engine files")
    stats = {}
    for name in sorted(old.keys() - existing):
        if old[name].read_bytes() == new[name].read_bytes():
            continue
        require(name in paths, f"unexpected upstream path: {name}")
        result = subprocess.run(["git", "diff", "--no-index", "--no-renames", "--numstat", "--",
                                 old[name], new[name]], text=True, capture_output=True)
        require(result.returncode == 1, f"cannot compare {name}: {result.stderr}")
        add, delete, _ = result.stdout.split("\t", 2)
        stats[name] = int(add), int(delete)
    missing = sorted(set(slots[-1].get("added_upstream_paths", [])) - stats.keys())
    require(not missing, f"upstream paths: missing {missing}")
    check_budget(stats, slots[-1])
    return {name: File(name not in paths, new[name].read_text(encoding="utf-8"), [])
            for name in paths | existing | set(slots[-1]["added_engine_files"])}


def revision_stats(base, head, paths):
    result = {}
    raw = git("diff", "--no-renames", "--numstat", base, head, "--", *paths)
    for line in raw.splitlines():
        added, deleted, name = line.split("\t")
        result[name] = int(added), int(deleted)
    return result


def workflow(data, manifest):
    job = re.search(r"(?ms)^  engine-ctest:\s*\n(.*?)(?=^  \S|\Z)", data)
    require(job, "missing engine-ctest job")
    commands = [shlex.split(line, comments=True) for line in job[1].replace("\\\n", " ").splitlines()
                if line.lstrip().startswith(("cmake --build ", "ctest "))]
    builds = [cmd for cmd in commands if cmd[0] == "cmake" and "--target" in cmd]
    tests = [cmd for cmd in commands if cmd[0] == "ctest" and "-R" in cmd]
    require(len(builds) == len(tests) == 1, "expected one engine build and ctest -R command")
    targets = builds[0][builds[0].index("--target") + 1:]
    regex = tests[0][tests[0].index("-R") + 1]
    match = re.fullmatch(r"\^test-chonk-\(([\w|-]+)\)\$", regex)
    require(match and not set(tests[0]).intersection({"-E", "-L", "-LE", "-I", "-N"}),
            "invalid CTest selection")
    names = ["test-chonk-" + name for name in match[1].split("|")]
    for actual, key in ((targets, "build_targets"), (names, "required_ctests")):
        require(len(set(actual)) == len(actual), f"duplicate {key}")
        exact(actual, manifest[key], key)


def launcher(data, names, veto):
    tree = ast.parse(data)
    aliases = {}

    def literal(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return aliases.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = literal(node.left), literal(node.right)
            if isinstance(left, str) and isinstance(right, str):
                return left + right
        return None

    def default(key, value):
        if key in veto:
            require(literal(value) in ("", "0", 0), f"launcher default must be off: {key}")
        if key == "CHONK_OSTINATO_PIN_FRAC":
            require(0 <= float(literal(value)) < 0.65, f"unsafe launcher default: {key}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = literal(node.value)
            if isinstance(value, str) and KEY.fullmatch(value):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = value
    used = set()
    for node in ast.walk(tree):
        key = literal(node)
        if isinstance(key, str) and KEY.fullmatch(key):
            used.add(key)
        if isinstance(node, ast.Dict):
            for k, value in zip(node.keys, node.values):
                default(literal(k), value)
        elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2:
            k, value = node.elts
            if not KEY.fullmatch(str(literal(value))):
                default(literal(k), value)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Subscript):
                    default(literal(target.slice), node.value)
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg and KEY.fullmatch(kw.arg):
                    used.add(kw.arg)
                    default(kw.arg, kw.value)
            if len(node.args) >= 2:
                key = literal(node.args[0])
                if getattr(node.func, "attr", "") in ("setdefault", "get", "getenv", "putenv"):
                    default(key, node.args[1])
                elif key in veto and literal(node.args[1]) in (1, "1"):
                    raise ValueError(f"launcher default must be off: {key}")
    require(not used - names, f"unregistered launcher keys: {sorted(used - names)}")


def registry(data, manifest):
    entries, turbo, policies, refs = {}, {}, {}, {}
    for number, raw in enumerate(data.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(("//", chr(35))):
            continue
        match = re.fullmatch(r"CHONK_(ENV_ENTRY|TURBO_ENTRY|DEAD_END_POLICY)\((.*)\)", line)
        require(match, f"malformed registry line {number}")
        fields = json.loads("[" + match[2] + "]")
        require(all(isinstance(s, str) for s in fields), f"malformed registry fields {number}")
        if match[1] == "DEAD_END_POLICY":
            require(len(fields) == 3 and all(fields), f"malformed registry policy {number}")
            ref, policy, _ = fields
            require(policy not in policies, f"duplicate registry policy: {policy}")
            policies[policy] = ref
            continue
        is_env = match[1] == "ENV_ENTRY"
        table = entries if is_env else turbo
        require(len(fields) == (6 if is_env else 2) and re.fullmatch("[A-Z][A-Z0-9_]+", fields[0]),
                f"malformed registry tuple {number}")
        key = fields[0]
        require(key not in table, f"duplicate registry key: {key}")
        if is_env:
            _, kind, default, bounds, owner, ref = fields
            require(kind in ("bool", "int", "float", "string", "path") and bounds and owner and ref,
                    f"malformed registry metadata: {key}")
            if ref != "NONE":
                refs[key] = ref
            entries[key] = default
        else:
            turbo[key] = fields[1]
    require(policies == manifest["registry_policies"], "dead-end policy inventory mismatch")
    require(refs == manifest["veto_refs"], "dead-end registry references mismatch")
    require(turbo.keys() <= entries.keys(), "unregistered Turbo keys")
    return entries, turbo


def engine_code(source, python):
    def token(match):
        text = match[0]
        if text[0] in "\"'R":
            value = match[2] if text.startswith('R"') else text[1:-1]
            return f'"{value}"' if value == "1" or KEY.fullmatch(value) else '""'
        return " " + "\n" * text.count("\n")

    if python:
        return PY_TOKENS.sub(token, source)
    return CPP_TOKENS.sub(token, source.replace("\\\n", ""))


def default_on(code, veto):
    for call in re.finditer(rf'\(\s*"({KEY.pattern})"\s*,\s*{TRUTHY}\s*[,)]', code):
        if call[1] in veto:
            return call[1]
    getter = rf'\b(?:std\s*::\s*)?getenv\s*\(\s*"({KEY.pattern})"\s*\)'
    for read in re.finditer(getter, code):
        if read[1] not in veto:
            continue
        before = code[max(0, read.start() - 100):read.start()]
        after = re.match(r"[^\n]*(?:\n[^\n]*){0,4}", code[read.end():])[0]
        assignment = re.search(r"(\w+)\s*=\s*$", before)
        if assignment and not re.match(r"\s*==", after):
            value = rf"\b{assignment[1]}\b"
            window = after
        else:
            value = re.escape(read[0])
            window = before + read[0] + after
        absent = rf"(?:!\s*{value}|{value}\s*==\s*(?:nullptr|NULL))"
        for check in re.finditer(rf"{absent}\s*\)*\s*(?:\|\||\?\s*{TRUTHY}\s*:)", window):
            if re.search(r"\bif\s*\(\s*$", window[:check.start()]):
                body = re.match(r"[^;{}]*\)\s*\{?\s*([^{}]*)", window[check.end():])
                if body and (re.match(r"return\s*(?:false|0)?\s*;", body[1]) or
                             re.search(r"\.store\(\s*false\b[^;]*;\s*return\s*;", body[1])):
                    continue
            return read[1]


def environment(files, manifest, launch):
    veto = set(manifest["dead_end_defaults_off"])
    require(REGISTRY in files, "missing environment registry")
    entries, turbo = registry(files[REGISTRY].text, manifest)
    for name in sorted(veto):
        require(name in entries, f"missing veto key: {name}")
        require(entries[name] in ("0", "") and turbo.get(name, "") in ("0", ""),
                f"registry default must be off: {name}")
    profile = re.findall(r'chonk_setenv_if_unset\("(\w+)",\s*"([^"]*)"\)', files[TURBO].text)
    require(len(profile) == len(turbo) and dict(profile) == turbo, "Turbo profile differs from registry")
    reads = re.compile(rf'"({KEY.pattern})"')
    for path, file in files.items():
        if path == REGISTRY or path.startswith("tests/"):
            continue
        if not path.endswith((".h", ".hpp", ".c", ".cpp", ".cu", ".cuh", ".inc", ".py")):
            continue
        code = engine_code(file.text, path.endswith(".py"))
        missing = set(reads.findall(code)) - entries.keys()
        require(not missing, f"unregistered engine keys in {path}: {sorted(missing)}")
        bad = default_on(code, veto)
        if bad:
            raise ValueError(f"engine default must be off: {bad} in {path}")
    if launch:
        launcher(launch.read_text(encoding="utf-8"), entries.keys(), veto)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--slot", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--patch", type=Path)
    mode.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--base-patch", type=Path)
    parser.add_argument("--workflow", type=Path)
    parser.add_argument("--launcher", type=Path)
    args = parser.parse_args()
    m = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(m["schema_version"] == 1, "unsupported manifest schema")
    require(re.fullmatch("[a-f0-9]{40}", m["base_commit"]), "invalid engine pin")
    paths = m["upstream_allowlist"]
    require(paths == sorted(set(paths)), "upstream list must be unique and sorted")
    ids = [s["slot"] for s in m["slots"]]
    require(ids == sorted(set(ids)), "invalid slot ordering")
    baseline = args.slot == "baseline"
    require(baseline or args.slot in ids, f"unknown slot {args.slot}")
    slots = [] if baseline else m["slots"][:ids.index(args.slot) + 1]
    paths = upstream_paths(m, slots)
    before = None
    if args.patch:
        require(not args.head, "--head requires --base")
        files = parse_patch(args.patch.read_bytes().decode())
        if args.base_patch:
            require(slots, "--base-patch requires a slot")
            before = parse_patch(args.base_patch.read_bytes().decode())
    else:
        require(slots and args.head and not args.base_patch, "expected --base and --head with a slot")
        if all(Path(ref).is_dir() and not (Path(ref) / ".git").exists() for ref in (args.base, args.head)):
            files = directory_pair(args.base, args.head, m, slots)
        else:
            repo = next((ref for ref in (args.head, args.base) if Path(ref).is_dir()), None)
            before = engine(args.base, m["base_commit"], repo)
            files = engine(args.head, m["base_commit"], repo)
    inventory(files, m, slots)
    if before is not None:
        inventory(before, m, slots[:-1])
        if args.base and not any(Path(ref).is_dir() for ref in (args.base, args.head)):
            stats = revision_stats(args.base, args.head, paths)
        else:
            stats = patch_stats(before, files, paths)
        check_budget(stats, slots[-1])
    if args.workflow:
        data = args.workflow.read_text(encoding="utf-8")
        workflow(data, m)
        pin = re.search(r'(?m)^  LLAMA_CPP_BASE_SHA: "?([a-f0-9]+)"?$', data)
        require(pin and pin[1] == m["base_commit"], "workflow engine pin mismatch")
    if slots:
        environment(files, m, args.launcher)
    else:
        require(not args.launcher, "launcher checks require the slot 05 registry")
    print(f"PASS slot {args.slot}: {len(paths)} upstream, {len(files) - len(paths)} added")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, SyntaxError, KeyError, IndexError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL: {error}")
