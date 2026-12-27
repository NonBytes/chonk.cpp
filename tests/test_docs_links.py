import re
import subprocess
from collections import Counter
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_ANCHORS = {
    ".github/CONTRIBUTING.md": (
        "contributing-to-chonkcpp start-with-a-reproducer test-the-change measure-performance "
        "open-a-pull-request"
    ),
    ".github/SECURITY.md": (
        "reporting-a-security-issue"
    ),
    "README.md": (
        "quickstart supported-models whats-new-in-v242 v241 v240 v23 v22 v21 gpus--speed hy41-flash-220b "
        "nemochonk-95b-and-glm-54-754b multi-user-serving--live-race nemochonk-95b-q8_0-mxfp4-v20 "
        "nemochonk-pp32k-prefill qwen4-35b-a3b-v20 quality--fidelity faq-architecture--receipts "
        "community--commercial contributors"
    ),
    "docs/BENCHMARKS.md": (
        "chonkcpp-benchmarks-and-methodology-v20-through-v24 v24-decode-and-prefill "
        "where-to-find-the-evidence v230-engine-f1abcd2-rtx-3090 what-changed-in-the-engine "
        "prefill-parity-with-the-earlier-v23-build one-server-for-long-prompts-and-drafts "
        "day-1-glm-54-and-deepseek-v41-flash-support v23-prefill-and-serving-update-rtx-5090--rtx-3090 "
        "rtx-5090-32-gb-prefill-linux-pcie-50-x16-driver-5959107 rtx-5090-single-user rtx-5090-serving "
        "rtx-3090-24-gb-windows-11 compatibility-and-evidence "
        "v21-prefill-and-serving-update-rtx-5090--rtx-3090 "
        "rtx-5090-32-gb-linux-pcie-50-x16-543-gbs-driver-5959902 "
        "rtx-3090-24-gb-windows-11-pcie-40-x16-ryzen-9-9950x3d2-64-gb-ram v20-five-gpu-baseline "
        "vast-hosts decode-and-prompt-processing from-v11-to-v20 concurrent-serving "
        "eight-coding-agents-on-one-gpu w31-token-agreement model-downloads-and-sha-256-checksums "
        "quantization-error archived-pack-evaluations qwen4-35b-a3b "
        "community-rtx-4070-12-gb-64-gb-ddr5-linux-cuda-sm_89 "
        "v3srchonkcpp-v200--35176-vs-carteakeymegachonk notes-for-other-12-gb-owners "
        "published-comparisons what-strata-measured windows-checks-and-credits experimental-flags"
    ),
    "docs/CLIENTS.md": (
        "connect-a-client-to-chonkcpp start-the-server set-the-context-per-slot claude-code "
        "cline-and-roo-code opencode continue open-webui other-openai-clients wsl2"
    ),
    "docs/LINUX.md": (
        "building-and-running-chonkcpp-on-linux build build-in-a-container run less-ram-than-the-model "
        "--pin-experts --disk-stream glm-54-deepseek-v41-flash-and-large-moe-models measurements "
        "measured-on-linux"
    ),
    "docs/V2_RELEASE_ROADMAP.md": (
        "chonkcpp-prebuilt-releases installation-and-upgrades release-archives engine-provenance"
    ),
    "examples/README.md": (
        "chonkcpp-real-world-multi-agent-workflows 1-launch-one-local-chonkcpp-server "
        "2-demo-a-parallel-developer-toolkit-builder-chonk_swarm_demopy "
        "3-demo-b-parallel-best-of-n-coding-solver--verifier-chonk_best_of_npy "
        "4-demo-c-100-offline-multi-file-code--pr-reviewer-chonk_pr_audit_swarmpy "
        "5-run-the-offline-cpu-test-suite"
    ),
    "release_bundle/COLAB_G4_GUIDE.md": (
        "one-click-google-colab-g4-companion-guide-rtx-pro-6000-blackwell-96-gb-sm_120 "
        "drop-in-readme-badge-snippet "
        "drop-in-readme-section-run-on-google-colab-g4-96-gb-blackwell-sm_120 "
        "run-nemochonk-nano-95b-a7b-live-on-google-colab-g4-96-gb-vram "
        "what-the-companion-notebook-runs-4-steps evidence--attribution-policy"
    ),
}
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+)$", re.MULTILINE)
DESTINATION = re.compile(r"(?:\]\(\s*|^ {0,3}\[[^\]\n]+\]:[ \t]*)(?:<([^>\n]+)>|((?:[^\s()]+|\([^()\s]*\))+))", re.M)


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if not value:
                continue
            if key == "id" or (tag == "a" and key == "name"):
                self.ids.append(value)
            elif key in ("src", "href"):
                self.links.append(value)
            elif key == "srcset":
                self.links.extend(item.split()[0] for item in value.split(",") if item.strip())


def prose(text):
    marker = None
    for line in text.splitlines():
        if marker:
            if re.fullmatch(r" {0,3}" + marker[0] + "{%d,}" % len(marker) + r"\s*", line):
                marker = None
        elif fence := re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            marker = fence[1]
        else:
            yield line


def slug(heading):
    text = re.sub(r"\s+#+\s*$", "", heading.strip())
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = unescape(re.sub(r"<[^>]*>", "", text))
    return re.sub(r"[^a-z0-9_ -]", "", text.lower()).replace(" ", "-")


def parse_page(path):
    data = path.read_bytes()
    assert data.isascii() and b"\r" not in data and data.endswith(b"\n"), path
    text = data.decode("ascii")
    assert not re.search(r"\u2013|\u2014|Not reported|Slot\s*#", text, re.I), path
    body = "\n".join(prose(text))
    assert not re.search(r"</details>[ \t]*\n {0,3}#{1,6}[ \t]", body, re.I), path
    refs = References()
    visible = re.sub(r"(`+).*?\1", "", body)
    refs.feed(visible)
    refs.close()
    refs.ids.extend(slug(title) for title in HEADING.findall(body))
    duplicates = [name for name, count in Counter(refs.ids).items() if count > 1]
    assert not duplicates, (path, duplicates)
    refs.links.extend(unescape(angle or plain) for angle, plain in DESTINATION.findall(visible))
    return refs


@pytest.fixture(scope="module")
def pages():
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.md"], cwd=ROOT
    ).decode("utf-8")
    return {name: parse_page(ROOT / name) for name in files.split("\0") if name}


def local_target(source, target):
    if not target:
        return source
    path = ROOT if target.startswith("/") else source.parent
    for part in target.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            assert path != ROOT, (source, target)
            path = path.parent
        else:
            assert path.is_dir() and part in {child.name for child in path.iterdir()}, (source, target)
            path = path / part
    assert path.is_file() or path.is_dir(), (source, target)
    return path


def test_relative_links_and_fragments(pages):
    for name, refs in pages.items():
        for link in refs.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            path = local_target(ROOT / name, unquote(url.path))
            if url.fragment:
                if path.is_dir():
                    path /= "README.md"
                key = path.relative_to(ROOT).as_posix()
                assert key in pages and unquote(url.fragment) in pages[key].ids, (name, link)


def test_published_fragments(pages):
    for name, required in PUBLISHED_ANCHORS.items():
        missing = set(required.split()) - set(pages[name].ids)
        assert not missing, (name, missing)


def test_readme_navigation(pages):
    readme = (ROOT / "README.md").read_text(encoding="ascii")
    assert len(readme.splitlines()) <= 160
    assert "\n\n### Source builds\n" in readme
    assert "source-builds" in pages["README.md"].ids
    visible = re.sub(r"<details\b.*?</details>", "", readme, flags=re.I | re.S)
    for anchor in (
        "whats-new-in-v250", "whats-new-in-v242", "v241", "v240", "v23", "v22", "v21",
        "hy41-flash-220b", "nemochonk-95b-and-glm-54-754b", "nemochonk-95b-q8_0-mxfp4-v20",
        "nemochonk-pp32k-prefill", "qwen4-35b-a3b-v20",
    ):
        assert re.search(rf'<a name="{anchor}"></a>\s*\[[^\]]+\]\(docs/[^)]+#{anchor}\)', visible), anchor
