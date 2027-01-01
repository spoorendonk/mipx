"""THIRD_PARTY_NOTICES.md names every source file that says it holds code
translated from HiGHS, and no file that is gone."""

import re

from page_examples import REPO_ROOT

SAYS_TRANSLATED = re.compile(r"translated from HiGHS|port of HiGHS|HiGHS's licence", re.I)


def test_notices_name_every_translated_file() -> None:
    page = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`((?:src|include)/[^`]+)`", page))
    translated = set()
    for folder in ("src", "include"):
        for path in (REPO_ROOT / folder).rglob("*.*"):
            # A comment's line break may fall within the phrase.
            text = re.sub(r"\s*\n\s*(?://+|\*)?\s*", " ", path.read_text(encoding="utf-8"))
            if SAYS_TRANSLATED.search(text):
                translated.add(path.relative_to(REPO_ROOT).as_posix())
    assert translated
    assert sorted(translated - named) == []
    assert [name for name in sorted(named) if not (REPO_ROOT / name).is_file()] == []
