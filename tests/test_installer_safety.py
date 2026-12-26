import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
PS = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass"]
WINDOWS = pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell 5.1 required")


def run(*args, **kwargs):
    if args[0] == PS[0]:
        env = kwargs.setdefault("env", os.environ.copy())
        env.pop("PSMODULEPATH", None)
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=60, **kwargs)


def linux(*args):
    prefix = []
    if os.name == "nt":
        if not shutil.which("wsl.exe"):
            pytest.skip("WSL unavailable")
        prefix = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec"]
        if subprocess.run([*prefix, "true"], capture_output=True, timeout=30).returncode:
            pytest.skip("Ubuntu-24.04 unavailable")
    elif sys.platform != "linux":
        pytest.skip("Linux required")
    result = run(*prefix, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_linux_syntax_and_dry_run():
    script = "scripts/install.sh"
    linux("bash", "-n", script)
    assert "linux-x64-cuda" in linux("bash", script, "--dry-run", "--version", "v2.4.2")
    source = (ROOT / script).read_text()
    assert "mktemp -d" in source and ".$$" not in source


LINUX_SETUP = r"""
set -eu
installer="$PWD/scripts/install.sh"
box=$(mktemp -d)
trap 'rm -rf -- "$box"' EXIT
export HOME="$box/home" TMPDIR="$box/tmp" PATH="$box/tools:/usr/bin:/bin"
unset CHONK_INSTALL_DIR CHONK_BIN_DIR PYTHON_BIN
root="$HOME/.local/share/chonk"
shim="$HOME/.local/bin/chonk"
mkdir -p "$TMPDIR" "$box/tools" "$box/bundle/bin" "$HOME/.local/bin" "$root/bin"
cd "$box"
printf 'cp "$HOME/../$(basename "$6")" "$5"\n' > tools/curl
chmod +x tools/curl
echo new > bundle/chonk_launch.py
echo binary > bundle/bin/llama-server
chmod +x bundle/bin/llama-server
ln -s llama-server bundle/bin/server-link
echo old > "$root/chonk_launch.py"
echo old > "$root/bin/llama-server"
echo model > "$root/my-model.gguf"
echo draft > "$root/bin/draft.GGUF"
echo private > "$root/bin/.notes"
identity=$(stat -c '%i:%s:%y' "$root/my-model.gguf")
install_bundle() {
    asset=chonk-test-linux-x64-vulkan.tar.gz
    tar -czf "$asset" bundle
    sha256sum "$asset" > SHA256SUMS.txt
    sh "$installer" --backend vulkan "$@"
}
check_files() {
    test "$(cat "$root/my-model.gguf")" = model
    test "$(stat -c '%i:%s:%y' "$root/my-model.gguf")" = "$identity"
    test "$(cat "$root/bin/draft.GGUF")" = draft
    test "$(cat "$root/bin/.notes")" = private
    test -z "$(ls -A "$TMPDIR")"
    test -z "$(find "$HOME" -name '*.install.*' -o -name '.chonk.*')"
}
"""


def test_linux_upgrade_preserves_files_and_updates_owned_shims():
    linux("bash", "-ec", LINUX_SETUP + r"""
ln -s ../share/chonk/chonk_launch.py "$shim"
install_bundle
test ! -L "$shim"
test -x "$shim"
test "$(cat "$root/chonk_launch.py")" = new
test -L "$root/bin/server-link"
check_files
echo stale >> "$shim"
install_bundle
grep -q chonk_launch.py "$shim"
if grep -q stale "$shim"; then exit 1; fi
check_files
""")


def test_linux_fresh_install_with_custom_bin_dir():
    linux("bash", "-ec", LINUX_SETUP + r"""
echo unrelated > "$shim"
install_bundle --install-dir "$HOME/fresh install" --bin-dir "$HOME/custom bin"
test "$(cat "$shim")" = unrelated
test -x "$HOME/custom bin/chonk"
test -x "$HOME/fresh install/bin/llama-server"
test "$(cat "$HOME/fresh install/chonk_launch.py")" = new
check_files
""")


@pytest.mark.parametrize("kind", ["file", "link", "dangling"])
def test_linux_refuses_unrelated_shim(kind):
    linux("bash", "-ec", LINUX_SETUP + r"""
case "$1" in
    file) echo unrelated > "$shim" ;;
    link) echo other > "$root-other"; ln -s "$root-other" "$shim" ;;
    dangling) ln -s "$box/missing" "$shim" ;;
esac
before=$(stat -c '%i:%N' "$shim")
if install_bundle 2>error; then exit 1; fi
grep -q -- '--bin-dir' error
test "$(stat -c '%i:%N' "$shim")" = "$before"
if [ "$1" = link ]; then test "$(cat "$root-other")" = other; fi
if [ "$1" = file ]; then test "$(cat "$shim")" = unrelated; fi
test "$(cat "$root/chonk_launch.py")" = old
check_files
""", "test", kind)


@pytest.mark.parametrize("collision", ["directory", "model"])
def test_linux_conflict_preserves_previous_bundle(collision):
    linux("bash", "-ec", LINUX_SETUP + r"""
mkdir "$root/zzz"
echo keep > "$root/zzz/notes"
if [ "$1" = model ]; then
    echo collision > bundle/my-model.gguf
else
    echo collision > bundle/zzz
fi
if install_bundle; then exit 1; fi
test "$(cat "$root/chonk_launch.py")" = old
test "$(cat "$root/bin/llama-server")" = old
test ! -e "$root/.chonk-install"
test ! -e "$root/bin/server-link"
test ! -e "$shim"
test "$(cat "$root/zzz/notes")" = keep
check_files
""", "test", collision)


@WINDOWS
def test_windows_syntax_and_dry_run():
    parsed = run(*PS, "-Command", r"""
$errors = $null
[void][System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path scripts/install.ps1), [ref]$null, [ref]$errors)
if ($errors) { $errors; exit 1 }
$PSVersionTable.PSVersion.ToString(2)
""")
    assert parsed.returncode == 0 and parsed.stdout.strip() == "5.1", parsed.stdout + parsed.stderr
    result = run(*PS, "-File", "scripts/install.ps1", "-DryRun", "-Version", "v2.4.2")
    assert result.returncode == 0, result.stderr
    assert "windows-x64-cuda" in result.stdout and "v2.4.2/SHA256SUMS.txt" in result.stdout


@WINDOWS
@pytest.mark.parametrize("collision", [None, "directory", "model"])
def test_windows_upgrade(tmp_path, collision):
    target = tmp_path / "old install"
    (target / "bin").mkdir(parents=True)
    launcher = target / "chonk_launch.py"
    server = target / "bin/llama-server.exe"
    launcher.write_bytes(b"old")
    server.write_bytes(b"old")
    files = [target / rel for rel in ("my-model.gguf", "bin/draft.GGUF", "bin/.notes")]
    for path in files:
        path.write_bytes(b"private")
    identity = [(path.stat().st_ino, path.stat().st_mtime_ns) for path in files]
    archive = tmp_path / "chonk-test-windows-x64-vulkan.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("chonk_launch.py", b"new")
        bundle.writestr("bin/llama-server.exe", b"binary")
        if collision == "model":
            bundle.writestr("my-model.gguf", b"collision")
        elif collision == "directory":
            (target / "zzz").mkdir()
            (target / "zzz/notes").write_bytes(b"private")
            bundle.writestr("zzz", b"collision")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS.txt").write_text(f"{digest}  {archive.name}\n")
    result = run(*PS, "-Command", r"""
function Invoke-WebRequest($Uri, $OutFile, [switch]$UseBasicParsing) {
    Copy-Item -LiteralPath (Join-Path $env:WEB ($Uri -split '/')[-1]) -Destination $OutFile
}
& .\scripts\install.ps1 -Backend vulkan -NoPath -InstallDir $env:TARGET
""", env=dict(os.environ, WEB=str(tmp_path), TARGET=str(target)))
    if collision:
        assert result.returncode != 0, result.stdout
        assert "Refusing" in result.stderr, result.stderr
        if collision == "directory":
            assert (target / "zzz/notes").read_bytes() == b"private"
        assert launcher.read_bytes() == server.read_bytes() == b"old"
        assert not (target / ".chonk-install").exists()
        assert not (target / "bin/chonk.cmd").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert launcher.read_bytes() == b"new" and server.read_bytes() == b"binary"
        assert (target / "bin/chonk.cmd").is_file()
    assert all(path.read_bytes() == b"private" for path in files)
    assert [(path.stat().st_ino, path.stat().st_mtime_ns) for path in files] == identity
    assert not any(p.is_dir() and p != target for p in tmp_path.iterdir())
