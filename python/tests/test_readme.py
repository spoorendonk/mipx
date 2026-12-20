"""The README's examples run as written and print what they say they print, and
every file that names the version names the same one.

Not run here: the install line, which would test the published main and not this
tree (its URL is checked), and the build line, which the gate runs itself, with
the build type that is the default, to make the CLI these tests use.
"""

import re
import tomllib

from page_examples import CLI, REPO_ROOT, blocks, check_console, check_python, run

README = REPO_ROOT / "README.md"


def test_python_example_prints_its_comments() -> None:
    (code,) = blocks(README, "python", "### Python")
    check_python(code)


def test_console_example_prints_its_lines() -> None:
    (console,) = blocks(README, "console", "### Command line")
    check_console(console)


def test_install_line_names_this_repository() -> None:
    install, *_ = blocks(README, "bash", "## Usage")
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
