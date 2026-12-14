"""A file given where a folder is needed gets one clear ``error:`` line.

``update``, ``watch`` and ``extract`` scan a folder, but only checked that the path
exists, so a single file got through. ``update`` and ``extract`` then crashed
creating ``app.py/graphify-out`` (``FileExistsError`` on Windows,
``NotADirectoryError`` elsewhere), and ``watch`` said it was watching the file but
never rebuilt anything.
"""
from __future__ import annotations

import sys

import pytest

from graphify import __main__ as mainmod


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A one-file project, as the current folder."""
    (tmp_path / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _exit_code(monkeypatch, *args: str) -> object:
    """Run the CLI in-process and return the exit code it stopped with."""
    monkeypatch.setattr(sys, "argv", ["graphify", *args])
    with pytest.raises(SystemExit) as exc:
        mainmod.main()
    return exc.value.code


@pytest.mark.parametrize(
    ("args", "command"),
    [
        (["update", "app.py"], "update"),
        (["watch", "app.py"], "watch"),
        (["extract", "app.py", "--code-only"], "extract"),
        (["app.py", "--code-only"], "extract"),  # `graphify <path>` runs `extract <path>`
    ],
    ids=["update", "watch", "extract", "bare-path"],
)
def test_file_instead_of_folder_is_one_clear_error(args, command, project, monkeypatch, capsys):
    # A watch that really started would never return: fail instead of hanging.
    monkeypatch.setattr("graphify.watch.watch", lambda *_: pytest.fail("started watching a file"))

    assert _exit_code(monkeypatch, *args) == 1

    err = capsys.readouterr().err
    assert err.count("error:") == 1
    assert "error: not a folder: " in err
    assert "app.py" in err
    assert f"'graphify {command} .'" in err
    assert [p.name for p in project.iterdir()] == ["app.py"]  # nothing was written


def test_extract_out_pointing_at_a_file_is_one_clear_error(project, monkeypatch, capsys):
    (project / "old.json").write_text("{}", encoding="utf-8")

    assert _exit_code(monkeypatch, "extract", ".", "--code-only", "--out", "old.json") == 1

    err = capsys.readouterr().err
    assert err.count("error:") == 1
    assert "error: --out needs a folder, not a file: " in err
    assert "old.json" in err
    assert (project / "old.json").read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("command", ["update", "watch", "extract"])
def test_missing_path_is_still_reported_as_not_found(command, project, monkeypatch, capsys):
    assert _exit_code(monkeypatch, command, "nope") == 1
    assert "error: path not found: " in capsys.readouterr().err


def test_watch_still_starts_on_a_folder(project, monkeypatch):
    watched = []
    monkeypatch.setattr("graphify.watch.watch", watched.append)
    monkeypatch.setattr(sys, "argv", ["graphify", "watch", str(project)])

    mainmod.main()

    assert watched == [project]
