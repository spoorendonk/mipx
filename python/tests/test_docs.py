"""The docs site builds without a warning, and its examples print what they say.

The C++ example is built and run by ctest (tests/CMakeLists.txt).
"""

import re
import sys
from pathlib import Path

import pytest
from page_examples import REPO_ROOT, blocks, check_console, check_python, run

DOCS = REPO_ROOT / "docs"
QUICKREF = DOCS / "quickref.md"
PAGES = [REPO_ROOT / "README.md", *sorted(DOCS.glob("*.md"))]


def test_site_builds_without_warnings(tmp_path: Path) -> None:
    build = [sys.executable, "-m", "sphinx", "-W", "-q", "-b", "html", str(DOCS), str(tmp_path)]
    run(build)
    for page in DOCS.glob("*.md"):
        assert (tmp_path / f"{page.stem}.html").exists()


def test_quickref_python_example_prints_its_comments() -> None:
    (code,) = blocks(QUICKREF, "python", "## Python")
    check_python(code)


def test_quickref_console_example_prints_its_lines() -> None:
    (console,) = blocks(QUICKREF, "console", "## Terminal")
    check_console(console)


def test_options_page_is_the_help_text() -> None:
    run([sys.executable, str(DOCS / "update_options.py"), "--check"])


def test_method_page_names_only_options_that_exist() -> None:
    option = re.compile(r"(?<![\w-])--[a-z][\w-]*")
    help_text = (DOCS / "options.md").read_text(encoding="utf-8")
    known = set(option.findall(help_text.replace("[no-]", "")))
    known |= set(option.findall(help_text.replace("[no-]", "no-")))
    # The page's names for a group of options and for a switch's two forms.
    known |= {"--dual", "--barrier-", "--pdlp-", "--presolve-x", "--no-presolve-x"}
    named = set(option.findall((DOCS / "method.md").read_text(encoding="utf-8")))
    assert "--gap-tol" in named
    assert named - known == set()


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page_has_no_issue_number(page: Path) -> None:
    assert re.findall(r"(?<![\w&/])#\d+\b", page.read_text(encoding="utf-8")) == []
