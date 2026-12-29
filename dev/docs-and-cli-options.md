# User documentation and CLI options

How the README, the docs site in `docs/` and the documentation of
`mipx-solve`'s options are kept. Read it before you add or change a CLI option,
edit the README or `docs/`, or change a `///` comment in a public header.

## Commands

```bash
# The docs site, in build/docs/html; needs doxygen on PATH
uv run --only-group docs sphinx-build -W -b html docs build/docs/html
# After changing a CLI option
python3 docs/update_options.py
# After changing tests/perf/miplib_benchmark_results.csv
python3 docs/update_results.py
```

## CLI options

A `mipx-solve` option is documented in `--help` and nowhere else. It has three
parts:

- its variable in `src/cli/options.h`;
- its entry in the table in `src/cli/help.cpp` (one or two lines, the default
  read from the code, no issue numbers or measurements);
- its branch in the parser in `src/cli/main.cpp`.

The parser refuses an option the table lacks, a test one the parser lacks.
`docs/options.md` is a copy that `docs/update_options.py` writes; pytest fails
when it is stale.

## What users read

- The README and `docs/` are for users: no issue numbers, commit hashes,
  development status, or numbers from a run written by hand. Likewise the
  `///` comments of the headers `docs/conf.py` lists, which the C++ reference
  shows; development notes go in `//` comments.
- The README's Results section and `docs/results.md` get their numbers from
  `docs/update_results.py`, between markers; a ctest and pytest fail when they
  differ. Only setup facts are written by hand. `tests/perf/README.md`, under
  "The whole MIPLIB 2017 benchmark set", says how to show a new run.
- A push that changes only documentation (the README, `docs/*.md`, `dev/`)
  skips the local CI, yet pytest runs the README's and `docs/quickref.md`'s
  examples and builds the docs site with `-W`: run pytest yourself after
  editing those.
- The README's examples need `build/mipx-solve`. The C++ example,
  `docs/examples/solve.cpp`, is a ctest.
- The version is in `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff` and the
  README's BibTeX: change all four, as pytest compares them.
- After changing `docs/figures/two_variables.lp`, which the examples solve,
  run `docs/figures/make_figure.py` (the README's figure, logos, favicon) and
  `make_card.py` beside it (link cards; needs the Inter font) again.
