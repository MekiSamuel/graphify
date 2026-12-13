"""Turn NumPy's "CPU too old for this build" import failure into an actionable message.

NumPy 2.4 raised the x86-64 baseline its wheels are built for to x86-64-v2
(SSE4.2, POPCNT, ...). On older or minimally-featured CPUs -- pre-2009 x86,
pre-2013 Atom, and VMs/hypervisors that hide those CPU flags from the guest --
``import numpy`` then raises::

    RuntimeError: NumPy was built with baseline optimizations:
    (X86_V2) but your machine doesn't support:
    (X86_V2).

graphify imports numpy lazily (clustering, dedup, export), so this surfaced partway
through a command: as a bare traceback from ``graphify extract``, ``cluster-only``
and ``export svg``, and as NumPy's raw text after "Rebuild failed" from ``graphify
update``, ``watch`` and the git hooks. Neither hinted at the fix, which is simply
installing a NumPy older than 2.4.

Detection matches NumPy's own message prefix and walks the exception chain, so it
also catches the error when another package (scipy, graspologic, ...) is the one
importing numpy. Anything else is left untouched for the caller to re-raise.
"""

from __future__ import annotations

import functools
import sys
from typing import Callable, TypeVar

_NUMPY_BASELINE_MARKER = "NumPy was built with baseline optimizations"

_F = TypeVar("_F", bound=Callable[..., object])


def is_numpy_cpu_baseline_error(exc: BaseException) -> bool:
    """True when ``exc`` (or anything in its cause/context chain) is NumPy's
    unsupported-CPU-baseline import failure."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, RuntimeError) and _NUMPY_BASELINE_MARKER in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def numpy_cpu_baseline_message() -> str:
    """User-facing explanation and fix, printed instead of the traceback."""
    return (
        "error: this CPU is not supported by the installed NumPy build.\n"
        "NumPy 2.4+ wheels require an x86-64-v2 CPU (SSE4.2/POPCNT). Older processors,\n"
        "and some virtual machines that hide those CPU flags, cannot import it.\n"
        "\n"
        "Fix: install a NumPy older than 2.4 into graphify's environment, e.g.\n"
        '  uv tool install --force graphifyy --with "numpy<2.4"\n'
        '  pipx runpip graphifyy install "numpy<2.4"\n'
        '  pip install "numpy<2.4"            (plain pip / virtualenv installs)\n'
        "\n"
        "On a VM, exposing the host CPU model to the guest (e.g. CPU type 'host')\n"
        "also fixes it without pinning NumPy."
    )


def exit_on_numpy_cpu_baseline_error(func: _F) -> _F:
    """Decorator for the CLI entry point: print the fix and exit 1 instead of a
    traceback when NumPy cannot load on this CPU. Other errors propagate."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # a wrapping ImportError can carry it as __cause__
            if not is_numpy_cpu_baseline_error(exc):
                raise
            print(numpy_cpu_baseline_message(), file=sys.stderr)
            raise SystemExit(1) from None

    return wrapper  # type: ignore[return-value]
