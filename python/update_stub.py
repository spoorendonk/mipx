"""Write the type stub of the extension module from the module itself.

Run it from a checkout after changing python/src/bindings.cpp:

    uv run --locked python python/update_stub.py

With `--check` it writes nothing, and fails when the committed stub is not the
module's; python/tests/test_docs.py runs that. The Python reference of the docs
site is read from the stub.
"""

import argparse
import importlib
import re
from pathlib import Path

from nanobind.stubgen import StubGen

STUB = Path(__file__).resolve().parent / "mipx" / "_core.pyi"
HEADER = "# Written by python/update_stub.py from python/src/bindings.cpp.\n\n"
# What nanobind writes for a class that Python cannot construct.
NO_INIT = re.compile(
    r"    def __init__\(self, /, \*args, \*\*kwargs\):\n        \"\"\".*?\"\"\"\n\n"
)


def generate() -> str:
    stub = StubGen(importlib.import_module("mipx._core"))
    stub.put(importlib.import_module("mipx._core"))
    return HEADER + NO_INIT.sub("", stub.get())


def main() -> None:
    parser = argparse.ArgumentParser(description="Write python/mipx/_core.pyi.")
    parser.add_argument("--check", action="store_true", help="only compare")
    args = parser.parse_args()
    text = generate()
    if not args.check:
        STUB.write_text(text, encoding="utf-8")
    elif not STUB.exists() or STUB.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{STUB} is not the module's: run python/update_stub.py")


if __name__ == "__main__":
    main()
