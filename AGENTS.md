<!-- wcp: CLAUDE.md base=1bac607d050f type=cpp-python -->
<!-- wcp-declined: 0a31dfa4139f Hooks Are Files In This Repository -->
<!-- wcp-declined: aa0470cfe1e7 Working Through Issues -->
<!-- wcp-declined: dc8b00a1938c Self-Review -->
<!-- wcp-declined: 7e7de94f1273 Testing Bindings -->
## Quick reference

```bash
# Configure and build: the library, build/mipx-solve and the tests
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
# The local gate's tests: C++, then Python (uv builds the bindings itself)
ctest --test-dir build --output-on-failure -LE solver-regression -j$(nproc)
uv run --locked --extra test pytest --tb=short -q
# One solve; prints "Objective: 3.3000000000e+01"
./build/mipx-solve docs/figures/two_variables.lp --quiet
# Every option and its default
./build/mipx-solve --help
```

# Project: mipx

## Overview

A from-scratch branch-and-cut MIP solver in C++23, with a CLI (`mipx-solve`)
and Python bindings via nanobind. Public headers are in `include/mipx/`,
sources in `src/{lp,mip,cuts,presolve,heuristics,io,cli}/`, gates and
benchmarks in `tests/perf/`, the Sphinx site users read in `docs/`, notes that
are not for users in `dev/`.

Read the page before you start the work:

| Before you | Read |
|---|---|
| run a gate on real instances, a benchmark or a timing, compare two arms (permuted copies), or change a MIP default (held-out sets) | `tests/perf/README.md` |
| change a tolerance, or a test that prunes, fixes or declares infeasible | `dev/tolerances.md` |
| change MIP search (restarts, in-tree presolve, the root heuristic gate, deterministic mode), an LP, MIP or presolve default, basis updates, sparse storage, BLAS or SIMD code | `dev/design-notes.md` |
| add a source file, a C++ test or a C++ dependency, change the build, run one test or the instance tests, install or bump the clang tools, or explain a build or test that fails or got slow | `dev/building-and-testing.md` |
| change Python code, `pyproject.toml`, `uv.lock`, the bindings or their tests, or a C++ interface they expose | `dev/python-bindings.md` |
| add or change a `mipx-solve` option, the README, `docs/` or a `///` comment in a public header | `dev/docs-and-cli-options.md` |

## Communication Style

Be terse. No preamble. No filler.

## Code Navigation

LSP for symbol questions (clangd needs a configured `build/`), a bounded
search for strings, then the slice around the hit. `presolve.cpp` is around
10,000 lines; `dual_simplex.cpp`, `dual_simplex_pass.cpp` and `lu.cpp` are
around 5,000 each, `mip_solve_run.cpp` around 3,000 and `mip_node_run.cpp`
around 2,000: never read them whole.

## Workflow

Issues, review rounds, the merge queue, scratch space and long runs follow
wcp's shared and group rules. Where this file is more specific, it wins.

- Trunk-based, linear history: commit to `main`. A feature branch is optional,
  cut from an up-to-date `main` (never from another feature branch),
  short-lived, landed by rebase or squash.
- Run the tests before calling work done, also for a change that looks trivial.
- The local CI in pre-push is the only gate. There are no GitHub Actions
  workflows; a future one runs at most weekly (`schedule`) or by hand
  (`workflow_dispatch`), never on push or pull request.
- A new or changed feature of the tree search (nodes, propagation, conflicts,
  branching, node cuts, restarts), opt-in too: its issue says how it works on
  several threads, or that it is for one thread only and why, and a 4-thread
  smoke passes before it lands (`tests/perf/README.md`, "Four-thread smoke").
- Follow the agreed plan. To change it, stop and say so; say when an approach
  is not working. No TODO placeholders or stubs unless asked.
- Several issues at once: propose parallel work and wait for the user's go.
  Subagents work in their own worktrees on branches from `main` and do not
  push or queue. Nothing merges without the user's approval. Integrate by fast-forward
  and cherry-pick, never a merge commit, then review the combined result.

## Hooks and Review

The git hooks are the files in `.githooks/`, the only hooks here. They call no
wcp, but gate a clone only once `core.hooksPath` is `.githooks`, which a fresh
clone lacks (`wcp init`, or `git config core.hooksPath .githooks`).

- `pre-commit` formats the staged C/C++ files, then refuses the commit while
  any tracked C/C++ file differs from `.clang-format`: reformat files you did
  not otherwise touch with `clang-format -i`, as a `style:` commit of its own
  before the functional change. It skips ruff and mypy, saying so, unless the
  environment has them (`uv.lock` does not).
- `commit-msg` enforces Conventional Commits with the types `feat`, `fix`,
  `refactor`, `test`, `docs`, `style`, `perf`, `chore`, `build` and `ci`.
  Subject at most 72 characters, saying why.
- `pre-push` refuses commits without a review receipt and, on `main`, merge
  and `fixup!`/`squash!`/`amend!` commits and a direct push while origin lands
  `main` through a merge queue. Then it runs the **Build & Test** blocks in a
  fresh worktree.
- Review happens on commits, never on uncommitted changes, and no subagent
  returns unreviewed work. On a clean tree, record the receipt with
  `git update-ref "refs/reviews/$(git rev-parse HEAD)" HEAD`, then
  `wcp queue submit`. A later commit, a review's fix included, needs its own.
  Without wcp, pre-push prints the review steps and the push line.
- Set `PRE_PUSH_QUEUE_LANDING=1` only when the user explicitly asks to push
  past the queue, never to get past the hook's refusal.
- Never `--no-verify` unless explicitly asked. Do not weaken a failing hook:
  fix the cause, or change the hook deliberately, say why in the commit, and
  say it upstream if wcp's default was wrong for everyone.
- Leave the `# wcp:` line in each hook, `.clang-tidy` and `.clangd`, and the
  comment lines at the top of this file: they are wcp's provenance records.
  Run `wcp doctor` (it changes nothing) after pulling and before editing a
  hook or this file. If `wcp` is not on PATH, say so; do not install it
  unasked.
- No Claude Code hooks in `.claude/`, which is untracked: enforcement belongs
  in `.githooks/`, where every contributor and the local CI run it.
- A push that changes only documentation (the README, `docs/*.md`, `dev/`)
  skips the local CI, yet pytest tests the README and `docs/`: run it yourself
  after editing those.

## Build & Test

```clean
if [ -d build ]; then find build -mindepth 1 -maxdepth 1 ! -name _deps -exec rm -rf {} +; fi
```

```build
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
```

```test
ctest --test-dir build --output-on-failure -LE solver-regression -j$(nproc) && { uv run --locked --extra test pytest --tb=short -q || test $? -eq 5; }
```

- Only pytest's exit 5 (no tests collected) passes the gate without a test
  run, so never import `mipx` through `pytest.importorskip` in a binding test:
  the gate would pass with no bindings installed.
- Keep the build Release: an unoptimized build fails instance tests on their
  wall-clock limits, which reads like a solver regression.
- The gate leaves out the instance tests (label `solver-regression`). Without
  the downloaded instances they report `Skipped`, which is not a pass.
- No wall-clock assertions in the default suite.
- Checkout paths go in `tests/test_paths.cpp` and nowhere else: an absolute
  path in a target-wide definition makes every file miss ccache in the gate.

## C++

- C++23 (`std::expected`, concepts, ranges, `constexpr`). Google-based style
  from `.clang-format` and `.clang-tidy`. `#pragma once`; few includes in
  headers, forward-declare. Namespace `mipx`; `Real` is `double`, `Int` and
  `Index` are `int`.
- The hooks run only the clang tools pinned in `.checking-tools`, from wcp's
  tools directory. `dev/building-and-testing.md` has the command that installs
  them, under "clang-format and clang-tidy".
- No gate runs clang-tidy: its findings are advice. On a complexity warning,
  split along the function's independent responsibilities, not mechanically;
  suppress it only when the domain makes the function complex, with a comment
  that says why.

## Architecture and Conventions

- **No external solver dependencies**: everything from scratch. One exception,
  bench-only and opt-in: `-DMIPX_BENCH_HIGHS=ON` fetches HiGHS, pinned by
  hash, for the comparison benches. The library, the CLI and the gate never
  link it. BLAS is loaded with `dlopen`, never linked.
- Implementing from a paper, pseudocode or reference code: match it exactly.
  No early exits, iteration limits, size caps or shortcuts that change
  behaviour, no heuristic approximations unless asked, every edge case kept.
  When in doubt, be faithful and let tests decide.
- Performance matters: profile before micro-optimizing, and do not give up
  speed for tidier code.
- Do not invent APIs, flags or methods: check that they exist, in current
  docs. Do not suppress a type error or lint finding: fix the cause.
- The README, `docs/` and the public headers' `///` comments are for users: no
  issue numbers, commit hashes, development status or hand-written run numbers.

## Issues

GitHub Issues through `gh`; HTTPS remotes, not SSH. Read one with
`gh issue view N --json title,body,labels,state,comments`. Write an issue to
be picked up cold: self-contained, no local paths, stable links. Do not open
one for a small follow-up: fix it inline or leave it.

## AGENTS.md Discipline

When a better instruction would have prevented a mistake, fix this file in the
same commit. Keep it at most 10,000 bytes: every session loads all of it.
What only one kind of work needs goes to a page in `dev/` or to
`tests/perf/README.md`, with a line in the table above that says when to read
it. `CLAUDE.md` is a symlink to this file.
