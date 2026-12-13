"""Corrupt graph.json produces an actionable error, not a raw traceback (#1536/#1537).

Three load paths call json.loads on graph.json — build_merge (`--update`),
affected.load_graph (`graphify prs`), and diagnostics._read_json_file
(`graphify diagnose`). A truncated / invalid file (incomplete write, power loss,
manual edit) must raise a clear RuntimeError with recovery guidance at each.

The commands must then turn that into one ``error:`` line. The CLI tests run the
real commands, because each one reads graph.json at its own call site.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from graphify.build import build_merge
from graphify.affected import load_graph
from graphify.diagnostics import _read_json_file

_CORRUPT = '{"nodes": [{"id": "a", "labe'   # truncated mid-object


def _corrupt(tmp_path):
    p = tmp_path / "graph.json"
    p.write_text(_CORRUPT, encoding="utf-8")
    return p


def test_build_merge_corrupt_graph_raises_runtimeerror(tmp_path):
    p = _corrupt(tmp_path)
    with pytest.raises(RuntimeError, match=r"Cannot read .*incremental merge|rebuild"):
        build_merge([], graph_path=p, dedup=False)


def test_affected_load_graph_corrupt_raises_runtimeerror(tmp_path):
    p = _corrupt(tmp_path)
    with pytest.raises(RuntimeError, match=r"Cannot read graph file|regenerate"):
        load_graph(p)


def test_diagnostics_read_corrupt_raises_runtimeerror(tmp_path):
    p = _corrupt(tmp_path)
    with pytest.raises(RuntimeError, match=r"Cannot parse|corrupted"):
        _read_json_file(p)


def test_valid_graph_still_loads(tmp_path):
    """Happy path unchanged: a well-formed graph.json loads without raising."""
    p = tmp_path / "graph.json"
    p.write_text(
        '{"nodes": [{"id": "a", "label": "a", "file_type": "code"}], "edges": []}',
        encoding="utf-8",
    )
    # none of these should raise
    load_graph(p)
    _read_json_file(p)
    build_merge([], graph_path=p, dedup=False)


REPO_ROOT = Path(__file__).resolve().parent.parent

_GRAPH = json.dumps(
    {
        "directed": False,
        "nodes": [
            {"id": "a", "label": "a", "file_type": "code", "source_file": "app.py"},
            {"id": "b", "label": "b", "file_type": "code", "source_file": "app.py"},
        ],
        "links": [{"source": "a", "target": "b", "relation": "calls"}],
    },
    indent=2,
)
_READ_COMMANDS = {
    "path": ["path", "a", "b"],
    "explain": ["explain", "a"],
    "section": ["section", "a"],
    "cluster-only": ["cluster-only", ".", "--no-label"],
    "export": ["export", "graphml"],
    "benchmark": ["benchmark"],
}
_UNREADABLE = {
    "empty": "",
    "truncated": _GRAPH[: len(_GRAPH) // 2],
    "conflict-markers": _GRAPH.replace(
        '"links"', '<<<<<<< HEAD\n  "links"\n=======\n  "links"\n>>>>>>> topic\n  "links"', 1
    ),
}


def _graphify(project: Path, args: list[str], graph_text: str) -> subprocess.CompletedProcess[str]:
    (project / "app.py").write_text("def a():\n    return b()\n\n\ndef b():\n    return 1\n", encoding="utf-8")
    out = project / "graphify-out"
    out.mkdir()
    (out / "graph.json").write_text(graph_text, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "GRAPHIFY_OUT")}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONHASHSEED"] = "0"  # keep main() from re-execing itself
    return subprocess.run(
        [sys.executable, "-m", "graphify", *args],
        cwd=project, env=env, capture_output=True, text=True, timeout=300,
    )


def _assert_one_error_line(proc: subprocess.CompletedProcess[str]) -> str:
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    errors = [line for line in proc.stderr.splitlines() if line.startswith("error: ")]
    assert len(errors) == 1, proc.stderr
    return errors[0]


@pytest.mark.parametrize("command", _READ_COMMANDS)
def test_read_command_reports_a_truncated_graph(tmp_path, command):
    proc = _graphify(tmp_path, _READ_COMMANDS[command], _UNREADABLE["truncated"])
    assert "could not load graph" in _assert_one_error_line(proc)


@pytest.mark.parametrize("damage", _UNREADABLE)
def test_error_names_the_file_and_how_to_recover(tmp_path, damage):
    error = _assert_one_error_line(_graphify(tmp_path, ["explain", "a"], _UNREADABLE[damage]))
    assert str(Path("graphify-out") / "graph.json") in error
    assert "delete it and re-run 'graphify extract'" in error


def test_graph_option_naming_another_json_file_is_reported(tmp_path):
    (tmp_path / "package.json").write_text('{"name": "app"}', encoding="utf-8")
    proc = _graphify(tmp_path, ["explain", "a", "--graph", "package.json"], _GRAPH)
    error = _assert_one_error_line(proc)
    assert "package.json is not a Graphify graph" in error
    assert "delete" not in error  # the file is fine, it is just the wrong one


@pytest.mark.parametrize("force", [[], ["--force"]], ids=["incremental", "force"])
def test_extract_refuses_an_unreadable_graph_without_a_traceback(tmp_path, force):
    # `extract` is what the other errors tell the user to run, so it must not
    # crash on the same file. It refuses to merge over it and says what to do.
    proc = _graphify(tmp_path, ["extract", ".", "--code-only", *force], _UNREADABLE["truncated"])
    assert "Delete the file and run a full rebuild" in _assert_one_error_line(proc)
    assert (tmp_path / "graphify-out" / "graph.json").read_text(encoding="utf-8") == _UNREADABLE["truncated"]
