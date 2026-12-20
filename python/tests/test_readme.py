"""The README's examples run as written and print what they say they print, and
every file that names the version names the same one.

Not run here: the install line, which would test the published main and not this
tree (its URL is checked), and the build line, which the gate runs itself, with
the build type that is the default, to make the CLI these tests use.
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
CLI = REPO_ROOT / "build" / "mipx-solve"


def blocks(language: str, heading: str) -> list[str]:
    """The fenced `language` blocks of the README section under `heading`."""
    start = README.index(f"\n{heading}\n") + len(heading) + 2
    end = re.search(r"^##", README[start:], flags=re.M)
    section = README[start : start + end.start() if end else None]
    return re.findall(rf"^```{language}\n(.*?)^```$", section, flags=re.S | re.M)


def run(command: list[str]) -> list[str]:
    """The lines `command` prints from the repository root."""
    result = subprocess.run(
        command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def test_python_example_prints_its_comments() -> None:
    (code,) = blocks("python", "### Python")
    expected = re.findall(r"^print\(.*\)  # (.*)$", code, flags=re.M)
    assert expected
    assert len(expected) == len(re.findall(r"^print\(", code, flags=re.M))
    assert run([sys.executable, "-c", code]) == expected


def test_console_example_prints_its_lines() -> None:
    # Not a skip: the gate builds the CLI before it runs pytest.
    assert CLI.exists(), f"{CLI} is not built: cmake --build build"
    (console,) = blocks("console", "### Command line")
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


def test_install_line_names_this_repository() -> None:
    install, *_ = blocks("bash", "## Usage")
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert install.split("#")[0].split() == [
        "pip",
        "install",
        f"git+{project['urls']['Repository']}",
    ]


def test_version_is_the_same_everywhere() -> None:
    patterns = {
        "CMakeLists.txt": r"^project\(mipx VERSION (\S+) ",
        "pyproject.toml": r'^version = "(.+)"$',
        "CITATION.cff": r'^version: "(.+)"$',
        "README.md": r"^  version = \{(.+)\},$",
    }
    versions = {}
    for name, pattern in patterns.items():
        found = re.findall(pattern, (REPO_ROOT / name).read_text(encoding="utf-8"), flags=re.M)
        assert len(found) == 1, f"{name}: {found}"
        versions[name] = found[0]
    assert len(set(versions.values())) == 1, versions
    assert run([str(CLI), "--version"]) == [f"mipx-solve {versions['CMakeLists.txt']}"]
