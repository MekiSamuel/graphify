"""An x86 CPU below NumPy's build baseline must get an actionable error.

NumPy 2.4 wheels require x86-64-v2. On older CPUs (and VMs hiding SSE4.2/POPCNT)
``import numpy`` raises ``RuntimeError: NumPy was built with baseline
optimizations: (X86_V2) but your machine doesn't support: (X86_V2).`` graphify
imports numpy lazily, so ``graphify extract`` ended in a bare traceback and
``graphify update`` in NumPy's raw text, with no hint that installing
``numpy<2.4`` fixes it.

The CLI tests put a stub ``numpy`` package first on PYTHONPATH that raises NumPy's
exact message and run the real commands, without needing an old CPU.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from graphify._numpy_compat import (
    exit_on_numpy_cpu_baseline_error,
    is_numpy_cpu_baseline_error,
)

PYTHON = sys.executable
REPO_ROOT = Path(__file__).resolve().parent.parent

# Verbatim from NumPy 2.4's import-time CPU check.
NUMPY_MESSAGE = (
    "NumPy was built with baseline optimizations: \n"
    "(X86_V2) but your machine doesn't support:\n"
    "(X86_V2)."
)


@pytest.fixture
def old_cpu_numpy(tmp_path: Path) -> Path:
    """A site dir whose ``numpy`` fails to import exactly like NumPy 2.4 on a pre-v2 CPU."""
    pkg = tmp_path / "stub_site" / "numpy"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f"raise RuntimeError({NUMPY_MESSAGE!r})\n", encoding="utf-8")
    return pkg.parent


@pytest.mark.parametrize("command", [["extract", "--code-only"], ["update"]], ids=["extract", "update"])
def test_cli_names_the_fix_on_an_unsupported_cpu(
    old_cpu_numpy: Path, tmp_path: Path, command: list[str]
) -> None:
    # `extract` let the error escape as a traceback. `update` rebuilds through
    # watch._rebuild_code(), whose catch-all reduced it to NumPy's raw text.
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "app.py").write_text(
        "def greet(name):\n    return helper(name)\n\n\ndef helper(name):\n    return name\n",
        encoding="utf-8",
    )
    # Only the stub and the checkout on PYTHONPATH: the caller's own PYTHONPATH
    # must not decide which numpy gets imported (ambient-environment rule).
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join([str(old_cpu_numpy), str(REPO_ROOT)])
    env["PYTHONHASHSEED"] = "0"  # keep main() from re-execing itself

    proc = subprocess.run(
        [PYTHON, "-m", "graphify", command[0], str(corpus), *command[1:]],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "Traceback" not in output, output
    assert "x86-64-v2" in output, output
    assert "numpy<2.4" in output, output


def test_detects_numpy_error_carried_as_cause() -> None:
    try:
        try:
            raise RuntimeError(NUMPY_MESSAGE)
        except RuntimeError as inner:
            raise ImportError("scipy could not import numpy") from inner
    except ImportError as outer:
        assert is_numpy_cpu_baseline_error(outer)


def test_unrelated_runtime_error_still_propagates() -> None:
    @exit_on_numpy_cpu_baseline_error
    def boom() -> None:
        raise RuntimeError("something else entirely")

    assert not is_numpy_cpu_baseline_error(RuntimeError("something else entirely"))
    with pytest.raises(RuntimeError, match="something else entirely"):
        boom()


def test_successful_entry_point_return_value_is_untouched() -> None:
    @exit_on_numpy_cpu_baseline_error
    def ok() -> int:
        return 7

    assert ok() == 7
