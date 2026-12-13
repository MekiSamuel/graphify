"""A code-only extract must not load tiktoken (and so must not touch the network).

`graphify.llm` used to build its tiktoken encoder at import time
(`_TOKENIZER = _get_tokenizer()`). `tiktoken.get_encoding("cl100k_base")`
downloads its BPE vocabulary from openaipublic.blob.core.windows.net on first
use (tiktoken 0.14: `requests.get()` with no timeout). `graphify extract`
imports `graphify.llm` unconditionally, so whenever tiktoken was installed (the
`all`, `openai`, `gemini` and `kimi` extras) even `graphify extract . --code-only`
made that request before parsing anything. Offline it cost a failed download
attempt; behind a proxy that accepts the connection but never answers, the
"local, no API key" build hung indefinitely before extracting a single file.

The encoder is now resolved on the first token estimate, which only the
semantic (LLM) path performs. These tests use a stub `tiktoken` that records
every `get_encoding` call instead of reaching the network.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

PYTHON = sys.executable
REPO_ROOT = Path(__file__).resolve().parent.parent

_STUB_TIKTOKEN = '''\
"""Test stub: records each get_encoding() call, then fails like an offline download."""
import os


def get_encoding(name):
    with open(os.environ["GRAPHIFY_TEST_TIKTOKEN_LOG"], "a", encoding="utf-8") as fh:
        fh.write(name + "\\n")
    raise ConnectionError("tiktoken stub: network access is not allowed in this test")
'''


@pytest.fixture
def recording_tiktoken(tmp_path: Path) -> tuple[Path, Path]:
    """A site dir with a stub ``tiktoken`` that logs calls, and the log path."""
    site = tmp_path / "stub_site"
    (site / "tiktoken").mkdir(parents=True)
    (site / "tiktoken" / "__init__.py").write_text(_STUB_TIKTOKEN, encoding="utf-8")
    return site, tmp_path / "tiktoken_calls.log"


def _env(site: Path, log: Path) -> dict[str, str]:
    # Only the stub and the checkout on PYTHONPATH: the caller's PYTHONPATH must
    # not decide which tiktoken gets imported (ambient-environment rule).
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join([str(site), str(REPO_ROOT)])
    env["GRAPHIFY_TEST_TIKTOKEN_LOG"] = str(log)
    env["PYTHONHASHSEED"] = "0"  # keep main() from re-execing itself
    return env


def _calls(log: Path) -> list[str]:
    return log.read_text(encoding="utf-8").split() if log.exists() else []


def test_code_only_extract_never_loads_the_tokenizer(
    recording_tiktoken: tuple[Path, Path], tmp_path: Path
) -> None:
    site, log = recording_tiktoken
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "app.py").write_text(
        "def greet(name):\n    return helper(name)\n\n\ndef helper(name):\n    return 'hi ' + name\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [PYTHON, "-m", "graphify", "extract", str(corpus), "--code-only"],
        capture_output=True,
        text=True,
        env=_env(site, log),
        timeout=300,
    )

    assert proc.returncode == 0, proc.stderr
    assert (corpus / "graphify-out" / "graph.json").exists(), proc.stdout + proc.stderr
    assert _calls(log) == [], (
        "code-only extract asked tiktoken for an encoding (a network download "
        f"on first use): {_calls(log)}"
    )


def test_importing_llm_does_not_load_the_tokenizer(recording_tiktoken: tuple[Path, Path]) -> None:
    site, log = recording_tiktoken
    proc = subprocess.run(
        [PYTHON, "-c", "import graphify.llm"],
        capture_output=True,
        text=True,
        env=_env(site, log),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert _calls(log) == []


def test_first_estimate_resolves_tokenizer_once_and_caches_it(
    recording_tiktoken: tuple[Path, Path],
) -> None:
    # The semantic path still gets tiktoken's counts when it is available, and a
    # failed load is cached as "no tokenizer" rather than retried per file.
    site, log = recording_tiktoken
    proc = subprocess.run(
        [
            PYTHON,
            "-c",
            "import sys, tempfile, pathlib\n"
            "import graphify.llm as llm\n"
            "d = pathlib.Path(tempfile.mkdtemp())\n"
            "files = [d / f'doc{i}.md' for i in range(3)]\n"
            "for f in files: f.write_text('x' * 1000)\n"
            "counts = [llm._estimate_file_tokens(f) for f in files]\n"
            "expected = (1000 + llm._PER_FILE_OVERHEAD_CHARS) // llm._CHARS_PER_TOKEN\n"
            "assert counts == [expected] * 3, counts\n",
        ],
        capture_output=True,
        text=True,
        env=_env(site, log),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    # Stub fails like an offline download -> chars/4 fallback, asked exactly once.
    assert _calls(log) == ["cl100k_base"]


def test_estimate_uses_a_working_tokenizer_on_first_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from graphify import llm

    loads: list[int] = []
    fake = type("E", (), {"encode": staticmethod(lambda s, **kw: [0] * 42)})()

    def fake_get_tokenizer():
        loads.append(1)
        return fake

    # Back to "not resolved yet"; monkeypatch restores whatever was there.
    monkeypatch.setattr(llm, "_TOKENIZER", llm._TOKENIZER_UNRESOLVED)
    monkeypatch.setattr(llm, "_get_tokenizer", fake_get_tokenizer)

    f = tmp_path / "notes.md"
    f.write_text("hello world", encoding="utf-8")
    expected = 42 + llm._PER_FILE_OVERHEAD_CHARS // llm._CHARS_PER_TOKEN
    assert llm._estimate_file_tokens(f) == expected
    assert llm._estimate_file_tokens(f) == expected
    assert loads == [1]
