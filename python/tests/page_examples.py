"""Runs the fenced examples of the README and the docs pages."""

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI = REPO_ROOT / "build" / "mipx-solve"


def blocks(page: Path, language: str, heading: str) -> list[str]:
    """The fenced `language` blocks of the page's section under `heading`."""
    text = page.read_text(encoding="utf-8")
    start = text.index(f"\n{heading}\n") + len(heading) + 2
    end = re.search(r"^##", text[start:], flags=re.M)
    section = text[start : start + end.start() if end else None]
    return re.findall(rf"^```{language}\n(.*?)^```$", section, flags=re.S | re.M)


def run(command: list[str]) -> list[str]:
    """The lines `command` prints from the repository root."""
    result = subprocess.run(
        command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def check_python(code: str) -> None:
    """Every print in `code` prints the comment behind it."""
    expected = re.findall(r"^print\(.*\)  # (.*)$", code, flags=re.M)
    assert expected
    assert len(expected) == len(re.findall(r"^print\(", code, flags=re.M))
    assert run([sys.executable, "-c", code]) == expected


def check_console(console: str) -> None:
    """Every `$ ./build/mipx-solve ...` prints the lines under it, in order."""
    # Not a skip: the gate builds the CLI before it runs pytest.
    assert CLI.exists(), f"{CLI} is not built: cmake --build build"
    examples = re.split(r"^\$ ", console, flags=re.M)[1:]
    assert examples
    for example in examples:
        command, *shown = example.splitlines()
        program, *args = command.split()
        assert program == "./build/mipx-solve"
        printed = iter(run([str(CLI), *args]))
        lines = [line for line in shown if line != "..."]
        assert lines
        for line in lines:
            # In order: `in` on an iterator consumes it up to the match.
            assert line in printed, f"{command}: {line}"
