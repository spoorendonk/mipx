"""Copy `mipx-solve --help` into the options page, word for word.

Run it from a checkout with the CLI built, after changing an option:

    python3 docs/update_options.py

With `--check` it writes nothing, and fails when the page's copy is not the
CLI's text; python/tests/test_docs.py runs that.
"""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "options.md"
CLI = ROOT / "build" / "mipx-solve"
BLOCK = re.compile(
    r"(<!-- mipx-solve --help: begin -->\n```text\n)(.*?)(```\n<!-- mipx-solve --help: end -->)",
    flags=re.S,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy mipx-solve --help into docs/options.md.")
    parser.add_argument("--check", action="store_true", help="only compare")
    args = parser.parse_args()
    page = PAGE.read_text(encoding="utf-8")
    text = subprocess.run([CLI, "--help"], capture_output=True, text=True, check=True).stdout
    updated, blocks = BLOCK.subn(lambda m: m[1] + text + m[3], page)
    if blocks != 1:
        raise SystemExit(f"{PAGE}: {blocks} marked blocks, not 1")
    if not args.check:
        PAGE.write_text(updated, encoding="utf-8")
    elif updated != page:
        raise SystemExit(f"{PAGE} is not {CLI.name} --help: run python3 docs/update_options.py")


if __name__ == "__main__":
    main()
