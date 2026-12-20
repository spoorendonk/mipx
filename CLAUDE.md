<!-- wcp: CLAUDE.md base=1bac607d050f type=cpp-python -->
<!-- wcp-declined: 0a31dfa4139f Hooks Are Files In This Repository -->
<!-- wcp-declined: aa0470cfe1e7 Working Through Issues -->
<!-- wcp-declined: dc8b00a1938c Self-Review -->
<!-- wcp-declined: 7e7de94f1273 Testing Bindings -->
# CLAUDE.md

## Quick reference

```bash
# Build the library, the CLI and the tests
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
# The gate's tests: C++, then Python, which builds the bindings itself
ctest --test-dir build --output-on-failure -LE solver-regression -j$(nproc)
uv run --locked --extra test pytest --tb=short -q
# One solve, objective 2.5800000000e+02
./build/mipx-solve tests/data/root_cuts_mip.lp --quiet
# The Python package in .venv, and a solve with it: 258.0
uv sync --locked --extra test
uv run --locked --extra test python -c "import mipx; print(round(mipx.solve_file('tests/data/root_cuts_mip.lp').objective, 6))"
# The docs site, in build/docs/html (the gate's pytest builds it too)
uv run --only-group docs sphinx-build -W -b html docs build/docs/html
# After a change to an option: copy --help into the options page
python3 docs/update_options.py
```

- Every option and its default: `./build/mipx-solve --help`.
- Commits land on main through the merge queue, reviewed (Git Workflow, Agent Self-Review).

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Communication Style

Be terse. No preamble. No filler.

## Code Navigation

Prefer narrow queries over full-file reads:

1. **LSP** for symbol questions. `goToDefinition`, `hover`, `documentSymbol`, `workspaceSymbol` answer "where is X / what's its signature" in a few tokens. Use before `Read`.
2. **Grep with `head_limit` (small) + `-n`** to locate lines. Start with `head_limit: 20`; raise only if inconclusive.
3. **Read with `offset`/`limit`** to fetch a slice around the hit. Full-file `Read` is fine for files under ~200 lines or when structure matters.

Know the symbol → LSP. Know a string, not its location → Grep. Full-file Read is the last mile.

This is a preference, not a prohibition. Shelling out to `grep`/`rg` is fine when the built-in tool can't do the job — filtering a pipe (`git log | grep`), or a session where the `Grep` tool isn't available. What matters is bounding the output, not which binary produces it.

## Development Workflow

```
plan (non-trivial) → implement → test → /review → wcp queue submit → lands on main
```

`.githooks/pre-commit` checks and does not fix: it runs `clang-format --dry-run -Werror` over every *tracked* C/C++ file, not just the staged ones, plus `ruff` and `mypy` through `uv run` where they can be run (a tool that cannot is reported and skipped). A commit is refused while any tracked file has drifted from `.clang-format`, and `--no-verify` is not the answer. Run `clang-format -i` on the files it names and commit that reflow as its own `style:` commit *before* the functional change, so the fix commit stays readable and reviewers can verify the reformat is semantically empty. Run tests locally before considering work done — don't skip the suite even on changes that look trivial. The pre-push hook is the final gate: it refuses merge commits on main and a push without a review receipt (see Agent Self-Review), then runs the `## Build & Test` blocks in a worktree of their own as a local CI. Main lands through a merge queue (see Git Workflow), so that local CI runs at the queue's runner: a session's `wcp queue submit` push runs none by default (unless the group's `[queue] session_gate` is on), and the runner lands each entry through this hook, on its host or a gate worker. That local CI is the only gate: there are no GitHub Actions workflows, and any future one runs at most weekly (`schedule`) or by hand (`workflow_dispatch`), never on push or pull request.

## Git Workflow

Trunk-based development with linear history on main. Commit directly to main, and land it through the merge queue when local gates pass.

**Main lands through a wcp merge queue.** Record the review receipt (see Agent Self-Review), then run `wcp queue submit`: it pushes HEAD and its receipt to origin as a queue entry, and rebases a HEAD that is behind main first (a conflict, or a rebase that changes a reviewed change, refuses the submit). The queue's runner rebases the entry onto main, gates it and lands it on main. The session is told by message whether it landed or why not; `wcp queue wait` (this session's entry by default), run as a background command, exits when the entry leaves the queue: 0 if it landed, 1 if refused, 4 if withdrawn, 5 if refused and withdrawn cannot be told apart, and 124 if `--timeout` (2 h by default) passed first. `wcp queue list` shows what is waiting, and `wcp queue submit --first` puts a fix of a red main ahead of the line. A direct `git push` to main is refused while the queue is set up, because origin carries `refs/wcp/merge-queue/main`. `PRE_PUSH_QUEUE_LANDING=1` marks the runner's own landing push. Set it yourself only when the user explicitly asks to push past the queue, never on your own to get past the hook's refusal.

Feature branches are optional for larger changes:
- Always branch from main. Run `git checkout main && git pull` first.
- Never branch from another feature branch.
- Keep branches short-lived; rebase or squash merge — no merge commits on main.

After the commit lands on main:
- **Bring local main up to `origin/main`**: `git pull --ff-only`. If the runner rebased the entry, the landed commits differ from yours and the pull refuses: `git fetch` and `git rebase origin/main` drop your commits that already landed.
- **Close any gh issue the work resolved**: `gh issue close <num> -c "<one-line note>"`. Do this for every issue the landed commits cover.
- **Delete the feature branch** if one was used, plus `git push origin --delete <branch>` if it was pushed. A rebased landing leaves the branch's commits off main, so `git branch -d <branch>` may refuse: check with `git cherry main <branch>` (every line prefixed `-` means already applied) and then `git branch -D`. Don't leave stale branches behind.

## This Document Carries A Provenance Line

The comment at the top of this file is wcp's record of the bytes it wrote, in the same scheme the hooks use. `wcp doctor` reads it to tell an edit you made from a version wcp has moved past, and it is where this project's type is recorded — there is no `.wcp/` directory and no config file beside it.

**The prose is yours.** wcp writes this document once and never rewrites it unasked; edit it freely. When wcp adds or changes a section you have not edited, `wcp doctor` names it and `wcp init --interactive` offers it, one section at a time; answering `n` declines that version for good. Leave the top line in place, and the tooling stays able to tell your changes from its own.

## Running wcp

wcp is a command-line tool installed once per machine, outside any repository. The hooks never call it, so a machine without it is still gated.

```sh
uv tool install git+https://github.com/spoorendonk/wcp   # once per machine; @vX.Y.Z for a release
uv tool upgrade wcp                                       # to update an install without a tag
uv tool install --force git+https://github.com/spoorendonk/wcp@vX.Y.Z   # to move a tagged one
wcp --help                                                # the commands; `wcp <command> --help` for each one
```

- **Run `wcp doctor`** after pulling, after updating wcp, and before editing the hooks or this file. It changes nothing, and every finding names the command that fixes it. It exits 1 only when the gate does not work, e.g. `core.hooksPath` is unset, which is how every fresh clone starts until someone runs `wcp init` in it.
- **Files wcp wrote carry a `wcp:` provenance line**: `# wcp:` in each hook, and the comment at the top of this file. Edit the files when the project needs to, but leave that line in place. It is how `wcp doctor` tells your edits apart from a newer wcp version.
- **If `wcp` is not on PATH**, say so rather than installing it unasked. Installing it is a machine-wide change.

## Hooks

Git hooks live in `.githooks/` (`core.hooksPath`, set to the relative `.githooks`) and are the only hooks in this repo. They were installed by [wcp](https://github.com/spoorendonk/wcp) (`wcp init`) and are committed like any other file; they call no wcp, so a clone without it is still gated once `core.hooksPath` is set. A wrong or too-strict hook is fixed here, and said upstream if wcp's default was wrong for everyone. See Running wcp for the `# wcp:` provenance line each one carries.

`.claude/` is untracked and carries no hooks. Don't add Claude Code hooks to it: agent-side hooks duplicated the git hooks' job while being invisible to anyone not running Claude Code, and the branch-creation one could not be satisfied from a git worktree at all. Enforcement belongs in `.githooks/`, where every contributor and the local CI run it.
- **Don't work around a failing hook by weakening it.** Fix the cause, or change the hook deliberately and say why in the commit.
- **Never use `git push --no-verify` or `git commit --no-verify`** unless explicitly asked. A failing hook is a signal.

## Issue Tracking

GitHub Issues is the tracker. Use the `gh` CLI.

- **Default to HTTPS** for GitHub remotes (`https://github.com/...`), not SSH.
- **Read an issue** with `gh issue view <num> --json title,body,labels,state,comments`. Plain `gh issue view <num>` is deprecated for programmatic use.
- Don't propose deferring work via a new gh issue unless it is substantial. Small follow-ups should be either fixed inline or left alone — don't open an issue just because you noticed something.

### Labelling Work In Progress

Label every issue you work on with `session:<name>`, where `<name>` is your session's name; if the session has none, ask for one. Every session acts as the same GitHub user, so the assignee cannot tell sessions apart. The label can, and the issue's timeline records when it was added and removed.

With wcp installed, use it: `claim` refuses an issue that is closed, an epic or held by another session (naming it), and when another session claims it at the same moment either fails (taking its label off) or warns. Add `--as <name>` unless the session is registered in a wcp group.

```sh
wcp claim <num>      # when you start; `wcp claim --list` shows what you hold here
wcp release <num>    # when you stop, hand over, or close it; never another session's label
```

On a machine without wcp, the same by hand:

```sh
gh label create "session:<name>" --color 5319E7 --force   # once per repo; --force makes it safe to repeat
gh issue edit <num> --add-label "session:<name>"          # when you start
gh issue edit <num> --remove-label "session:<name>"       # when you stop, hand over, or close it
```

- **Add it when you start**, including on issues already underway when you adopt this.
- **Remove it when you stop, hand over, or close the issue.** A label left on an issue nobody is working on reads as a claim.
- **If your session is renamed**, relabel the issues you hold.
- **To see what a session holds:** `gh issue list --label "session:<name>"`, or across repositories `gh search issues --owner <owner> --label "session:<name>" --state open`.

### Writing Issues

Issues get picked up later in fresh sessions, often by a different agent with no access to the author's machine. Write them to be picked up cold:

- **Self-contained.** Body must carry all needed context: problem, motivation, acceptance criteria, repro steps. Don't assume the reader has the current conversation.
- **No local references.** No local file paths, local repo paths, or machine-specific locations (`/home/user/...`, `~/code/foo/bar.py`, "see my other checkout"). Dead links in a fresh session.
- **Prefer stable external links.** GitHub permalinks, paper URLs, RFCs, official docs.
- **Be vague about local code context.** Describe the concept rather than the path; hint that the agent can search under `..`, `../..`, or `~/code/`.

## Agent Self-Review

**Any agent or agent team that produces code must run `/review` on its own changes before that code can merge to main.** No subagent returns unreviewed work; no orchestrator merges unreviewed work. This applies to every agent team, not just the parallel-issue workflow.

**Then record the review, and queue it with the commit**, or `wcp queue submit` refuses it:

```sh
git update-ref "refs/reviews/$(git rev-parse HEAD)" HEAD
wcp queue submit
```

The receipt, `refs/reviews/<sha>`, records that a review happened at that commit and nothing more; `wcp queue submit` pushes the commit and its receipt together as one queue entry, and the runner lands the commit on main (see Git Workflow). A later commit has no receipt, so the commit that fixes what a review found needs reviewing too. Record it only on a clean tree — commit first, then review, then record — or it names a commit that does not contain what was read.

## Parallel Issue Workflow

When the user brings multiple gh issues to work on at once:

1. **Propose parallelism first.** Offer it explicitly and wait for confirmation — don't silently start serial work.
2. **Orchestrator role.** Spawn one subagent per issue (Agent tool with `isolation: "worktree"`). Subagents branch from main, not from the orchestrator's working branch, and work in their own git worktree. Pass each subagent its gh issue number and any plan file path.
3. **Subagents self-review** per the Agent Self-Review rule above. Subagents commit locally in their worktree and **do not push or queue** — worktrees share `.git`, so the orchestrator sees their commits via `git log <branch>` with no network round-trip.
4. **No merging without user OK.** Subagents never merge into main; the orchestrator never merges a subagent's branch without explicit user approval.
5. **Final combined review, then queue.** The orchestrator integrates all approved branches into local main, runs `/review` over the merged result, and only then records the receipt and queues it (`wcp queue submit`, as above). No pushes or queue entries — of main or feature branches — happen before that final review.

**Integrate without merge commits.** "Merge" above means the result, not the command: main keeps linear history, so `git merge --no-ff` is wrong here. Nothing refuses a merge commit at `wcp queue submit`; the runner's landing push, through the pre-push hook, refuses one on main. Fast-forward the first branch (`git merge --ff-only <branch>`), then `git cherry-pick` each remaining branch's commits in order. Cherry-picked branches are no longer ancestors of main, so `git branch -d` will refuse them: verify with `git cherry main <branch>` (every line prefixed `-` means already applied) and then `git branch -D`.

## Commit Messages

Conventional Commits. The commit-msg hook enforces format.

- `type: description` or `type(scope): description`
- Types: `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `perf`, `chore`, `build`, `ci`
- Subject ≤72 chars. Focus on **why**, not what.

## CLAUDE.md Discipline

When Claude gets something wrong, fix CLAUDE.md in the same commit. It's a living document — update it whenever better instructions would have prevented the mistake.

## Complexity

When a complexity warning fires, don't extract methods mechanically. Ask: what are the independent responsibilities here? Split along those boundaries. If the function is genuinely complex because the domain is, add a comment explaining why and suppress the warning.

## Plan Adherence

**Follow the agreed plan.** If you think a plan should change, stop and discuss — don't silently diverge. The same goes outside a written plan: if your current approach isn't working, say so out loud — don't quietly switch strategies. Implement everything specified; don't leave TODO placeholders or stub implementations unless explicitly asked.

## Reference Correctness

When implementing from papers, pseudocode, or open-source references:
- Match the reference algorithm exactly. No early exits, iteration limits, size caps, or "optimization" shortcuts that change behavior.
- Only introduce heuristic approximations when explicitly asked.
- Implement edge cases and special handling — don't simplify them away.
- When in doubt, be faithful to the reference and let tests verify correctness.

## Common Mistakes

- **Don't invent APIs — verify they exist.** Check that functions, flags, and methods actually exist before using them.
- **Don't ignore type errors.** If mypy/clang-tidy flags something, fix the root cause — don't suppress.
- **Don't use deprecated patterns.** Check current docs, not training data.
- **Performance matters.** Most of our code is solvers — profile before micro-optimizing, but don't sacrifice perf for "clean code".

## C++

- Target C++23. Use modern features (`std::expected`, concepts, ranges, `constexpr`).
- Style: Google-based, enforced by `.clang-format` and `.clang-tidy`.
- clang-format and clang-tidy are **22.1.8**, the group's one toolchain
  version, pinned in `.checking-tools` (#769). The hooks run only the pinned
  build in wcp's tools directory, never `.venv/bin` or PATH, so **every host
  that commits here, or gates the queue, needs both installed there**; a
  commit fails without clang-format. Plain uv, no wcp needed, once per host:

  ```sh
  # The hooks ignore a relative XDG_DATA_HOME, so this does too.
  case "${XDG_DATA_HOME:-}" in /*) b=$XDG_DATA_HOME ;; *) b=$HOME/.local/share ;; esac
  for t in clang-format clang-tidy; do
    d="$b/wcp/tools/$t/22.1.8"
    UV_TOOL_DIR="$d" UV_TOOL_BIN_DIR="$d/bin" uv tool install "$t==22.1.8.*"
  done
  ```

  Bump the pin in `.checking-tools` and `pyproject.toml`'s `dev` group
  together. `uv sync` also puts both in `.venv/bin` (the `dev` group, which
  `uv run` installs by default), for editors. CMake's configure check
  searches the tools directory, then `.venv/bin`, then PATH: a missing tool
  or another major version is a warning, or an error with
  `MIPX_REQUIRE_CLANG_TOOLS=ON` (on by default when `CI` is set).
- mipx registers no `clang_tidy:` tests, so no gate runs clang-tidy
  (`.githooks/tidy`, wcp's runner for them, finds none) and `.clang-tidy`
  keeps `WarningsAsErrors` empty. `.clang-tidy` and `.clangd` are wcp's
  copies with mipx's settings over them (their `# wcp:` line names the base):
  `.clang-tidy` sets its header filter explicitly (22's default takes every
  non-system header, `_deps/` included), and it and `.clangd` pass
  `-Wno-c2y-extensions`, as clang 22 makes Catch2's `__COUNTER__` an error
  under the build's `-Wpedantic -Werror` (#262).
- Use `#pragma once` for include guards.
- Minimize includes in headers. Forward-declare where possible.

## CMake

- `set(CMAKE_EXPORT_COMPILE_COMMANDS ON)` for clang-tidy.
- Use FetchContent for dependencies.
- One `CMakeLists.txt` per directory with source files.

## Testing (GoogleTest)

- Test files: `<module>_test.cpp` in `tests/`.
- Name tests descriptively: `TEST_F(SolverTest, ReturnsOptimalForFeasibleInput)`.
- Terse output: `GTEST_BRIEF=1` prints only failures, `ctest --progress` collapses the running list, `CMAKE_INSTALL_MESSAGE=LAZY` suppresses install chatter. Don't remove these.

## LSP

Install `clangd-lsp@claude-plugins-official` plus `clangd` itself (`apt install clangd` or from LLVM). Devkit ships `.clangd` pointing at `build/compile_commands.json` (produced by `CMAKE_EXPORT_COMPILE_COMMANDS ON`). Prefer `LSP` tool queries (`goToDefinition`, `hover`, `documentSymbol`) over `Read` for symbol questions.

## Python

- Style: enforced by `ruff` (format + lint) and `mypy --strict`, configured in `pyproject.toml`.
- All functions must have full type annotations (mypy strict mode).
- Use built-in generics (`list[int]`, `dict[str, Any]`) and `|` union syntax.

## Testing (pytest)

- Test files: `test_<module>.py` in `tests/`.
- Name tests descriptively: `test_solver_returns_optimal_for_feasible_input`.
- Use `conftest.py` for shared fixtures, `pytest.mark.parametrize` for data-driven tests.
- Terse output: `pyproject.toml` bakes in quiet defaults for pytest (`addopts`), mypy (`pretty = false`), and ruff (`output-format = "concise"`). Override per-invocation (`pytest -v`, `mypy --pretty`) when debugging; don't edit the defaults.

## Dependencies

- Pin with `>=` lower bounds in `pyproject.toml`. Use `uv` or `pip`.

## LSP

Install `pyright-lsp@claude-plugins-official`. Pyright reads `[tool.mypy]` and project layout from `pyproject.toml` — no extra config needed. Prefer `LSP` tool queries (`goToDefinition`, `hover`, `documentSymbol`, `workspaceSymbol`) over `Read` for symbol questions.

## nanobind Bindings

- Place bindings in `bindings/`, separate from core C++ logic. One file per module: `bind_<module>.cpp`.
- C++ `camelCase` methods → Python `snake_case` via nanobind. Use `nb::arg("name")` for Python-friendly parameter names.

## Ownership and Lifetime

- Default: nanobind manages ownership. Use `nb::rv_policy::reference` only when C++ retains ownership and guarantees the object outlives Python references.
- Never return raw pointers without explicit lifetime annotation.
- Prefer returning by value or `std::shared_ptr`. Document ownership on each binding that transfers or shares it.

## Type Conversions

- Use automatic conversions for standard types (`std::string` ↔ `str`, `std::vector` ↔ `list`).
- Use `nb::ndarray` for NumPy interop — specify dtype and shape constraints.

## Testing

- Test bindings from Python using pytest, not from C++. The binding is an implementation detail.
- Ensure round-trip tests: create in Python → pass to C++ → get result back.

# Project: mipx

A from-scratch branch-and-cut MIP solver in C++23 with Python bindings via nanobind.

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

pytest runs through `uv run --locked --extra test`, which builds the bindings
from the checkout it runs in (scikit-build-core, into `build/{wheel_tag}` and
that checkout's `.venv`) and tests those, so the gate's fresh worktree tests
the pushed tree. `[tool.uv] cache-keys` in `pyproject.toml` makes a kept
`.venv` rebuild after a C++ or bindings edit. `--locked` fails on a `uv.lock`
that no longer matches `pyproject.toml` instead of rewriting it. A gate host
needs `uv` on its PATH (and network for the build requirements, and the
`dev` group's clang-format and clang-tidy wheels, ~45 MB, on a cold uv cache),
and the system package `doxygen` for the docs site's tests: without it they
are skipped with a warning, and configure warns too. A pytest that cannot run fails the gate; only exit 5 (no tests
collected) passes. So the binding tests import `mipx` plainly, never through
`pytest.importorskip`: a skipped module collects nothing, exits 5 and would
pass a tree whose bindings were never installed (#255). This build is the
pyproject's configuration (no TBB, no GPU, portable SIMD), separate from the
CMake build above.

The commit and push gates run **correctness tests only**. The tests themselves
take ~4s; the pytest step adds the bindings' build. The instance-driven Netlib/MIPLIB tests are labelled
`solver-regression` and excluded: they assert objectives under wall-clock
limits, so they gate on the machine and the build type as much as on the code.
Run them deliberately:

```bash
ctest --test-dir build -L solver-regression --output-on-failure
```

The instance gate (#208) classifies Netlib/MIPLIB results against `.solu`
and the expected lists in `tests/perf/instance_gate/`; a wrong answer always
fails it. It carries both labels, so the hooks skip it:

```bash
ctest --test-dir build -L instance-gate --output-on-failure
```

See `tests/perf/README.md` for running it directly and regenerating the lists.
Without instance files it reports `Skipped`, not a pass; `-V` shows which
listed instances it did not run (#341).

The CPU barrier gate (#330) runs every Netlib LP through both barrier
normal-equations backends and takes about six minutes on one thread (dense
~5 min, sparse ~70 s, of which ~26 s is pilot87, nearly all crossover), so
`-L solver-regression` now runs it too. Its second test (#358) runs one
later column-generation master per CommaLAB instance the same way, generating
them from the archives fetched by `tests/data/download_commalab.sh` (see
`tests/perf/README.md`).
To run both on their own:

```bash
ctest --test-dir build -L barrier-gate --output-on-failure
```

Don't add new wall-clock assertions to the default suite. Timing work belongs
in a benchmark bed with recorded baselines, not in pass/fail unit tests — see
#213 for folding this label into the MIPLIB benchmark suite.

Keep `CMAKE_BUILD_TYPE` in the build command. `CMakeLists.txt` also defaults it
to Release when unset, so both paths agree; the explicit flag documents the
requirement at the call site. It matters because several benchmark tests carry
wall-clock limits (`MIPLIB: gen ...` allows 20s, against ~1.2s optimized), so
an unoptimized build fails them on timing alone — which reads like a solver
regression rather than a build problem.

If C++ tests suddenly get slower, check `CMAKE_BUILD_TYPE` in
`build/CMakeCache.txt` before suspecting the code: `pip install -e .`
reconfigures this same `build/` directory.

### Running a single C++ test

```bash
ctest --test-dir build -R "test_name_regex" --output-on-failure
```

All C++ tests compile into a single `mipx-tests` binary (Catch2). You can also run it directly:

```bash
./build/tests/mipx-tests "test name or tag"
```

Configure with `-DMIPX_FP_CONTRACT_OFF=ON` before building and running the C++
suite to include the Gomory tie-break regression (#524).

### CMake options

| Option | Default | Purpose |
|---|---|---|
| `MIPX_USE_TBB` | auto-detect | Parallel tree search (`apt install libtbb-dev`) |
| `MIPX_USE_GPU` | ON when CMake finds CUDA | GPU acceleration (barrier, PDLP). `MIPX_USE_CUDA` is its deprecated name |
| `CMAKE_CUDA_ARCHITECTURES` | `native` with a GPU, else `all-major` | CUDA device code; nvcc's own default may not run on the GPU at hand (#192) |
| `MIPX_BUILD_PYTHON` | auto-detect | Build nanobind Python extension (ON when Python 3.12 dev is found) |
| `MIPX_BUILD_CLI` | ON | Build `mipx-solve` CLI |
| `MIPX_SIMD_ISA` | native | SIMD codegen: `off`, `avx2`, `native`; on aarch64 `neon` turns the NEON kernels on, and every other value leaves them off (#933) |
| `MIPX_FP_CONTRACT_OFF` | OFF | Disable FP contraction in the CPU C++ library and CLI on GCC and Clang, including Apple Clang. Use scalar rounding and summation order in the dense LU and dual simplex kernels, and break tableau cut candidate ties by column index. Keep benchmark and baseline builds on the default pending the #524 timing comparison. |
| `MIPX_STRICT_WARNINGS` | ON | `-Werror` |
| `MIPX_USE_CCACHE` | ON | Use `ccache`/`sccache` as compiler launcher when installed |
| `MIPX_USE_BLAS` | auto-detect (OFF in the wheel) | BLAS-3 for the barrier's sparse NE Cholesky blocks, loaded at run time (#290) |
| `MIPX_REQUIRE_CLANG_TOOLS` | ON when `CI` is set, else OFF | Fail configure, not warn, on a missing clang-format/clang-tidy or one of another major version than `.checking-tools` pins (#262) |
| `MIPX_RELEASE_LTO` | OFF | Link-time optimization and `-fno-math-errno` in Release builds. Configure fails with CUDA on (add `-DMIPX_USE_GPU=OFF`) or without compiler support for either. Off because it did not make mipx faster on Linux, nor did a profile-guided build (#893; `tests/perf/README.md` has the recipe) |

A `MIPX_RELEASE_LTO` static library holds the compiler's intermediate code, so
link it with the same compiler; Clang on Linux also needs `-fuse-ld=lld`.

On macOS the default Apple Clang build works with the Command Line Tools. The
barrier's dense blocks run on Accelerate: `--threads 1` keeps it to one thread
(from macOS 15; earlier, `--threads` does not reach it), with more it picks the
number itself, and `VECLIB_MAXIMUM_THREADS` caps it. For a Homebrew OpenBLAS
instead, configure a fresh build directory with
`-DCMAKE_PREFIX_PATH="$(brew --prefix openblas)"`.

`CMAKE_CUDA_ARCHITECTURES` is cached at first configure, so a `build/` made
before #192 keeps nvcc's default (75), whose code the driver cannot JIT for an
sm_86 GPU. PDLP then skips the GPU and solves on the CPU, and the `[gpu]`
tests skip. Reconfigure with `cmake -U CMAKE_CUDA_ARCHITECTURES -B build`.

`MIPX_USE_CCACHE` is opportunistic — a no-op if neither tool is on PATH, and it
never overrides a `CMAKE_CXX_COMPILER_LAUNCHER` you set yourself. It matters
because the pre-push gate builds from scratch on every push: measured on a
12-core box, that compile goes from ~52s to ~5s with a warm cache.

The gate builds in a fresh worktree at a new path under
`${XDG_CACHE_HOME:-~/.cache}/local-ci` each push (unless
`hooks.localCiWorktree` keeps one between pushes), and ccache keys on the
compile command, so it only hits there with `base_dir` set in the user's
ccache config to a directory above both checkouts (e.g. `$HOME`). That
rewrites absolute path *arguments* but not `-D` values: an absolute path in a
target-wide definition makes every file of the target miss direct mode, and
the files that expand it miss outright. Keep checkout paths in
`tests/test_paths.cpp`, the one file that carries them (#217: 96% → 99.5%
hits, second-worktree build ~19s → ~11s). A system path, the same in every
checkout, is harmless as a per-source definition: `sparse_cholesky.cpp`
carries the BLAS library's (#290).

The `clean` block deliberately keeps `build/_deps`, so a build in place in
this checkout rebuilds everything of ours but does not re-clone Catch2 and
nanobind — ~12s of network that validates nothing about this codebase. A
fresh pre-push worktree has no `_deps` to keep, so it clones them again. Use
`rm -rf build` for a genuine full reset, e.g. when a dependency pin changes.

**Ninja is optional.** The build blocks don't name a generator, so
`export CMAKE_GENERATOR=Ninja` is enough to use it if `ninja` is installed.
Measured here it is worth about 10%: clean cycle 4.8s → 4.3s, incremental
0.6s → 0.4s. Real, but not enough to make ninja a build requirement, so Make
stays the default.

**Switching generators requires `rm -rf build`**, not the `clean` block. The
preserved `_deps/*-subbuild` directories record the generator that created
them, and the mismatch surfaces as a `CMake step for nanobind failed` error
from inside FetchContent rather than as anything mentioning generators.

### Test data

Netlib/MIPLIB instances are not in git. Download before running benchmarks:

```bash
./tests/data/download_netlib.sh          # full Netlib LP set
./tests/data/download_miplib.sh          # full MIPLIB 2017 set
./tests/data/download_miplib.sh --small  # curated small subset
```

Tests skip automatically when instances are missing.

## Architecture

All code under `mipx::` namespace. Key type aliases: `Real` = `double`, `Int` = `int`, `Index` = `int`.

### Core modules (`src/`)

- **`lp/`** — LP solvers: dual simplex (Devex pricing + BFRT), sparse Markowitz LU with Forrest-Tomlin or product-form updates, interior-point barrier (CPU + GPU/cuDSS), PDLP (CPU + CUDA kernels), exact iterative refinement
- **`mip/`** — Branch-and-bound: node queue, domain propagation, branching strategies
- **`cuts/`** — Cut pool, Gomory MIR separation, cut manager, custom separators
- **`presolve/`** — Reductions and postsolve stack
- **`heuristics/`** — Rounding, diving, RINS, RENS, feasibility pump, local branching, symmetry-aware, budget management
- **`io/`** — MPS/LP readers (mmap + bulk decompress), MPS writer, solution file reader
- **`cli/`** — `mipx-solve` CLI entry point

Outside `src/`: `include/mipx/` (public headers), `tests/` (Catch2, instances
in `tests/data/`), `docs/` (the Sphinx site, what users read), `dev/` (design notes, tolerances and
old benchmark notes, not for users).

### Key types

- `SparseMatrix` — CSR-primary storage with lazy CSC transpose built on demand
- `LpProblem` — LP/MIP problem data (objective, bounds, constraints, integrality)
- `LpSolver` — Abstract LP solver interface (dual simplex, barrier, PDLP backends)
- `MipSolver` — Branch-and-cut MIP solver orchestrating all components

### Python bindings (`python/`)

- `python/src/bindings.cpp` — nanobind module exposing core API
- `python/tests/test_api.py` — pytest tests for the Python interface
- `python/mipx/_core.pyi` — the module's typed stub, which the site's Python
  reference is read from. After a change to `bindings.cpp`, write it again:
  `uv run --locked --extra test python python/update_stub.py`
- `python/tests/test_docs.py` — builds the docs site with `-W`, runs its
  examples and compares the stub with the module; the C++ example,
  `docs/examples/solve.cpp`, is a ctest. The C++ reference shows the `///`
  comments of the headers `docs/conf.py` lists, which are for users: no issue
  numbers there, and development notes in `//` comments
- `python/tests/test_readme.py` — runs the README's Python and console examples
  and compares what they print, so it needs `build/mipx-solve`. It also holds
  the version in `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff` and the
  README's BibTeX to one value
- Build with `-DMIPX_BUILD_PYTHON=ON`

### Performance benchmarks (`tests/perf/`)

Regression gates and benchmark scripts for Netlib LP, MIPLIB MIP, Mittelman, and dual simplex. Key scripts:

- `run_full_gate.sh` — full performance gate
- `run_dual_perf_gate.sh` — dual simplex regression gate
- `run_mip_regression_gate.sh` — MIP regression gate
- `check_regression.py` — shared regression checking logic

## Project-specific conventions

- CSR-primary sparse storage; lazy CSC built on demand — never store both eagerly.
- The LU basis update is a true Forrest-Tomlin update (the spike in U, one row
  eta per update; #543) on the default LP path (#609). The MIP's dual simplex
  and `--legacy-lp-defaults` keep the product form, which the code also calls
  "FT": `SparseLU::updateFromFtranColumn` stores each update as a column eta
  built from the FTRAN'd entering column `B^-1 a_q` (all of it, not a U
  spike), and FTRAN and BTRAN apply them (`applyFTSparse`,
  `applyFTTransposeSparse`).
- LP defaults changed in #609: `DualSimplexOptions::legacy()` and
  `PresolveOptions::legacy()` are the old ones, and `MipSolver` starts from
  `DualSimplexOptions::mip()`: `legacy()` with the faster passes that keep its
  path (#894).
- Hand-written SIMD goes through `src/simd.h`, whose portable type the tests
  hold the others to. Raw intrinsics elsewhere only for what its types have no
  operation for, beside a scalar loop (`nonzeroIndices`'s AVX-512 compress).
- `PresolveOptions`' member defaults are those of an LP for any method.
  `PresolveOptions::dualSimplex()` holds an LP's for the dual simplex (#846),
  `PresolveOptions::barrier()` an LP's for the barrier (#865; not where its
  GPU loop may run, which keeps the member defaults) and
  `PresolveOptions::mip()` a MIP's (#737). A presolve rule that only one LP
  method's panel or a MIP panel supports goes on there, not in its member
  default (e.g. the aggregator, not measured under PDLP).
  `MipSolver` and `mipx-solve` start from the one that fits the model and the
  LP method, `BasisStore` from `dualSimplex()`.
- Dual simplex uses Devex pricing + bound flipping ratio test (BFRT).
- Debug builds enable ASan + UBSan automatically.
- A `mipx-solve` option is documented in `--help` and nowhere else: its
  variable goes in `src/cli/options.h`, its entry in the table in
  `src/cli/help.cpp` (one or two lines, the default read from the code, no
  issue numbers or measurements), its branch in the parser in
  `src/cli/main.cpp`. The parser refuses an option the table lacks, and a
  test refuses one the parser lacks. `docs/options.md` holds a copy that
  `python3 docs/update_options.py` writes; the gate fails when it is stale.
- The README and `docs/` are for users: no issue numbers, commit hashes,
  development status, or numbers from a run written by hand (#1007). The
  README's figure, the logos and the favicon are drawn by
  `docs/figures/make_figure.py`, the link cards by `make_card.py` beside it
  (it needs the Inter font); run both again after changing
  `docs/figures/two_variables.lp`, which the examples solve.
- No external solver dependencies — everything from scratch. One exception,
  for bench targets only and opt-in: `-DMIPX_BENCH_HIGHS=ON` (OFF by default)
  fetches HiGHS (a release tag, pinned by hash) for `mipx-lpseq-replay-highs`,
  the HiGHS side of the LP sequence comparison (#268; Simon, 2026-11-17), and
  `mipx-presolve-bench-highs`, the HiGHS side of the presolve-only bench
  (#287). The mipx library, CLI and tests never link it, and the gates build
  without it.
  BLAS and LAPACK are allowed as dense kernels, not solvers (Simon,
  2026-11-23): `MIPX_USE_BLAS` (on when CMake finds a BLAS, OpenBLAS
  preferred) runs the supernode blocks of the barrier's sparse Cholesky
  (#290) on BLAS-3, with mipx's own loops as the fallback when no BLAS is
  found. BLAS threads follow `BarrierOptions::threads` (the CLI's
  `--threads`), so one-thread panels stay one-thread. The library is
  `dlopen`ed on first use, never linked: OpenBLAS reserves its thread pool
  when it loads, which failed every mipx binary under `ulimit -v`, barrier or
  not. Keep it that way. On macOS without an OpenBLAS in CMake's search path
  it is the system's Accelerate (#806), which takes one thread or its own
  choice of many, not a count.
- CUDA code lives alongside CPU code in the same directories (`.cu` files).
