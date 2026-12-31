"""The docs site builds without a warning, and its examples print what they say.

The C++ example is built and run by ctest (tests/CMakeLists.txt).
"""

import html
import os
import re
import shutil
import sys
import warnings
from pathlib import Path

import pytest
from page_examples import REPO_ROOT, blocks, check_console, check_python, run

DOCS = REPO_ROOT / "docs"
QUICKREF = DOCS / "quickref.md"
STUB = REPO_ROOT / "python" / "mipx" / "_core.pyi"
PAGES = [REPO_ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
ISSUE_NUMBER = re.compile(r"(?<![\w&/])#\d+\b")


@pytest.fixture(scope="session")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The site, built as docs/conf.py says; skipped where there is no doxygen."""
    if not os.path.isfile(os.environ.get("MIPX_DOXYGEN", "")) and not shutil.which("doxygen"):
        message = "no doxygen on PATH: the docs site is not built (apt install doxygen)"
        warnings.warn(message, stacklevel=1)
        pytest.skip(message)
    out = tmp_path_factory.mktemp("site")
    doxygen_out = tmp_path_factory.mktemp("doxygen")
    build = [sys.executable, "-m", "sphinx", "-W", "-q", "-b", "html", str(DOCS), str(out)]
    run(["env", f"MIPX_DOXYGEN_OUT={doxygen_out}", *build])
    return out


def rendered_text(page: Path) -> str:
    """What a reader sees of a page: no tags, links or scripts."""
    source = re.sub(r"<(script|style)\b.*?</\1>", "", page.read_text(encoding="utf-8"), flags=re.S)
    return html.unescape(re.sub(r"<[^>]+>", "", source))


def test_site_builds_without_warnings(site: Path) -> None:
    for page in DOCS.glob("*.md"):
        assert (site / f"{page.stem}.html").exists()


def test_cpp_reference_shows_the_headers(site: Path) -> None:
    text = rendered_text(site / "cpp.html")
    assert "Load a copy of the model." in text
    assert ISSUE_NUMBER.findall(text) == []


def test_python_reference_shows_the_stub(site: Path) -> None:
    page = site / "autoapi" / "mipx" / "index.html"
    names = re.findall(r"^(?:class|def) (\w+)", STUB.read_text(encoding="utf-8"), flags=re.M)
    assert "MipSolver" in names
    anchors = set(re.findall(r'id="mipx\.(\w+)"', page.read_text(encoding="utf-8")))
    assert set(names) - anchors == set()
    assert ISSUE_NUMBER.findall(rendered_text(page)) == []


def test_stub_is_the_module() -> None:
    run([sys.executable, str(REPO_ROOT / "python" / "update_stub.py"), "--check"])


def test_quickref_python_example_prints_its_comments() -> None:
    (code,) = blocks(QUICKREF, "python", "## Python")
    check_python(code)


def test_quickref_console_example_prints_its_lines() -> None:
    (console,) = blocks(QUICKREF, "console", "## Terminal")
    check_console(console)


def test_options_page_is_the_help_text() -> None:
    run([sys.executable, str(DOCS / "update_options.py"), "--check"])


def test_benchmark_numbers_are_the_committed_rows() -> None:
    # Also a ctest; here for a change to the pages only, before which pytest is run by hand.
    run([sys.executable, str(DOCS / "update_results.py"), "--check"])


@pytest.mark.parametrize("page", [DOCS / "method.md", STUB], ids=lambda page: page.name)
def test_page_names_only_options_that_exist(page: Path) -> None:
    option = re.compile(r"(?<![\w-])--[a-z][\w-]*")
    help_text = (DOCS / "options.md").read_text(encoding="utf-8")
    known = set(option.findall(help_text.replace("[no-]", "")))
    known |= set(option.findall(help_text.replace("[no-]", "no-")))
    # The method page's names for a group of options and for a switch's two forms.
    known |= {"--dual", "--barrier-", "--pdlp-", "--presolve-x", "--no-presolve-x"}
    named = set(option.findall(page.read_text(encoding="utf-8")))
    assert "--pre-root-set-search" in named
    assert named - known == set()


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page_has_no_issue_number(page: Path) -> None:
    assert ISSUE_NUMBER.findall(page.read_text(encoding="utf-8")) == []
