# Python package and bindings

Conventions for the Python code, the nanobind module and their tests. Read it
before you change anything under `python/`, `pyproject.toml` or `uv.lock`, or a
C++ interface that the bindings expose.

## Commands

```bash
# The Python package in .venv, and a solve with it; prints 33.0
uv sync --locked --extra test
uv run --locked --extra test python -c "import mipx; print(round(mipx.solve_file('docs/figures/two_variables.lp').objective, 6))"
# The Python tests; uv builds the bindings itself
uv run --locked --extra test pytest --tb=short -q
# After changing python/src/bindings.cpp
uv run --locked --extra test python python/update_stub.py
```

pytest's `uv run` builds the bindings itself, from the checkout it runs in and
again after a C++ or bindings edit, in the pyproject's configuration (no TBB,
GPU or BLAS, SIMD off): a build of its own in `build/{wheel_tag}`, separate
from CMake's. `--locked` fails on a stale `uv.lock` instead of rewriting it.

## Python code

ruff (format and lint) and `mypy --strict` as `pyproject.toml` configures
them: full annotations, `list[int]`, `X | None`. Dependencies get `>=` floors;
only the clang tools are pinned exactly. Use `uv`.

## Bindings

- The bindings are one nanobind module, `python/src/bindings.cpp`
  (`mipx._core`), apart from the core C++. `camelCase` becomes `snake_case`;
  name parameters with `nb::arg("name")`.
- nanobind owns by default. Use `nb::rv_policy::reference` only when C++ keeps
  ownership and outlives every Python reference; no raw pointer without a
  lifetime annotation; prefer a value or `std::shared_ptr`, and document
  ownership where a binding transfers or shares it.
- Use nanobind's automatic conversions for standard types (`std::string`,
  `std::vector`), and `nb::ndarray` with dtype and shape for NumPy.
- `python/mipx/_core.pyi` is the module's stub, which the site's Python
  reference is read from: write it again after a change to `bindings.cpp`, with
  `python/update_stub.py` as above; pytest compares the two.

## Tests

- Test bindings from Python, not from C++, with round trips:
  `python/tests/test_<module>.py`, descriptive names, `parametrize` for
  data-driven tests.
- Binding tests import `mipx` plainly, never through `pytest.importorskip`. A
  pytest that cannot run fails the gate; only exit 5 (no tests collected)
  passes. A skipped module collects nothing and would pass a tree whose
  bindings were never installed (#255).
