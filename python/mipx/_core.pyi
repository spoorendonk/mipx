# Written by python/update_stub.py from python/src/bindings.cpp.

"""Python bindings for the mipx branch-and-cut solver"""

from collections.abc import Sequence
import enum


class Status(enum.Enum):
    """How a solve ended."""

    Optimal = 0
    """Solved: to the tolerances, and for a MIP to the gap tolerance."""

    Infeasible = 1
    """No point satisfies the model."""

    Unbounded = 2
    """The objective improves without limit."""

    IterLimit = 3
    """Stopped at the iteration or the work limit of an LP."""

    TimeLimit = 4
    """Stopped at the time limit."""

    NodeLimit = 5
    """Stopped at the node limit."""

    Error = 6
    """The solve failed, for instance numerically."""

    ObjectiveCutoff = 7
    """The dual simplex passed an objective cutoff, which only C++ can set."""

class Sense(enum.Enum):
    """The direction of the objective."""

    Minimize = 0

    Maximize = 1

class VarType(enum.Enum):
    """The type of a column."""

    Continuous = 0

    Integer = 1

    Binary = 2

    SemiContinuous = 3
    """Zero, or between its semi-continuous lower bound and its upper bound."""

    SemiInteger = 4
    """As SemiContinuous, and integer."""

class RootLpPolicy(enum.Enum):
    """The method that solves the root LP."""

    DualDefault = 0
    """The dual simplex."""

    BarrierRoot = 1
    """The barrier, with crossover."""

    PdlpRoot = 2
    """PDLP."""

    ConcurrentRootExperimental = 3
    """A race of the methods."""

class SearchProfile(enum.Enum):
    """How far the search leans on strong branching, estimates and restarts."""

    Stable = 0

    Default = 1

    Aggressive = 2

class ParallelMode(enum.Enum):
    """How several threads share the search."""

    Deterministic = 0
    """
    The search repeats run to run, unless a time limit ends it or one of its stages.
    """

    Opportunistic = 1
    """Threads go on as soon as they can; runs may differ."""

class HeuristicRuntimeMode(enum.Enum):
    """As ParallelMode, under an older name."""

    Deterministic = 0

    Opportunistic = 1

class LpProblem:
    """
    A model: columns with bounds, costs and types, and rows between two sides. Its lists are copied when read, so assign a whole list to change one. The coefficients come from the file it was read from.
    """

    def __init__(self) -> None: ...

    @property
    def name(self) -> str:
        """The model's name."""

    @name.setter
    def name(self, arg: str, /) -> None: ...

    @property
    def sense(self) -> Sense:
        """Minimize or maximize."""

    @sense.setter
    def sense(self, arg: Sense, /) -> None: ...

    @property
    def num_cols(self) -> int:
        """The number of columns."""

    @num_cols.setter
    def num_cols(self, arg: int, /) -> None: ...

    @property
    def obj(self) -> list[float]:
        """The cost of each column."""

    @obj.setter
    def obj(self, arg: Sequence[float], /) -> None: ...

    @property
    def col_lower(self) -> list[float]:
        """The lower bound of each column; -inf for none."""

    @col_lower.setter
    def col_lower(self, arg: Sequence[float], /) -> None: ...

    @property
    def col_upper(self) -> list[float]:
        """The upper bound of each column; inf for none."""

    @col_upper.setter
    def col_upper(self, arg: Sequence[float], /) -> None: ...

    @property
    def col_type(self) -> list[VarType]:
        """The type of each column."""

    @col_type.setter
    def col_type(self, arg: Sequence[VarType], /) -> None: ...

    @property
    def col_names(self) -> list[str]:
        """The name of each column."""

    @col_names.setter
    def col_names(self, arg: Sequence[str], /) -> None: ...

    @property
    def num_rows(self) -> int:
        """The number of rows."""

    @num_rows.setter
    def num_rows(self, arg: int, /) -> None: ...

    @property
    def row_lower(self) -> list[float]:
        """The lower side of each row; -inf for none."""

    @row_lower.setter
    def row_lower(self, arg: Sequence[float], /) -> None: ...

    @property
    def row_upper(self) -> list[float]:
        """The upper side of each row; inf for none."""

    @row_upper.setter
    def row_upper(self, arg: Sequence[float], /) -> None: ...

    @property
    def row_names(self) -> list[str]:
        """The name of each row."""

    @row_names.setter
    def row_names(self, arg: Sequence[str], /) -> None: ...

    @property
    def obj_offset(self) -> float:
        """A constant added to the objective."""

    @obj_offset.setter
    def obj_offset(self, arg: float, /) -> None: ...

    def has_integers(self) -> bool:
        """Whether any column is integer, binary or semi-integer."""

class BasisStatus(enum.Enum):
    """Where a column or a row stands in a basis."""

    Basic = 0

    AtLower = 1

    AtUpper = 2

    Fixed = 3
    """Nonbasic, with equal bounds."""

    Free = 4
    """Nonbasic at zero, without a finite bound."""

class LpResult:
    """The outcome of an LP solve."""

    @property
    def status(self) -> Status:
        """How the solve ended."""

    @property
    def objective(self) -> float:
        """The objective value, in the model's own sense."""

    @property
    def iterations(self) -> int:
        """Iterations of the simplex."""

    @property
    def work_units(self) -> float:
        """The work done, a measure that does not depend on the machine's speed."""

class DualSimplexSolver:
    """
    The dual simplex LP solver alone, with warm starts and duals. It solves the model as given, without the presolve and the LP folding of MipSolver and mipx-solve, which leave no basis of the model. Integer columns are taken as continuous. Quiet unless set_verbose(True).
    """

    def __init__(self) -> None: ...

    def load(self, problem: LpProblem) -> None:
        """
        Load a copy of ``problem``, dropping any basis and solution. Raises ValueError when an array's length does not match num_cols or num_rows.
        """

    def solve(self) -> LpResult:
        """
        Solve from the current basis, or cold from a crash basis when there is none.
        """

    def get_status(self) -> Status:
        """How the last solve ended."""

    def get_objective(self) -> float:
        """
        The objective value of the last solve. Raises RuntimeError until a solve since the last load, set_basis or clear_basis.
        """

    def get_primal_values(self) -> list[float]:
        """The value of each column. Raises as get_objective does."""

    def get_dual_values(self) -> list[float]:
        """The dual value of each row. Raises as get_objective does."""

    def get_reduced_costs(self) -> list[float]:
        """The reduced cost of each column. Raises as get_objective does."""

    def get_basis(self) -> list[BasisStatus]:
        """
        One BasisStatus per column, then one per row, of the loaded model; empty until a solve or set_basis since the last load or clear_basis.
        """

    def set_basis(self, basis: Sequence[BasisStatus]) -> None:
        """
        Start the next solve from ``basis``: one BasisStatus per column, then one per row, with exactly one Basic per row. Raises ValueError otherwise, RuntimeError before a load.
        """

    def clear_basis(self) -> None:
        """Forget the basis, so the next solve starts cold."""

    def set_iteration_limit(self, limit: int) -> None:
        """Most iterations of one solve."""

    def get_iteration_limit(self) -> int:
        """The limit set, or the default."""

    def set_work_limit(self, limit: int) -> None:
        """
        Cap on one solve's work count (deterministic: ticks plus factorization work), 0 for none (the default); reaching it ends the solve as IterLimit.
        """

    def get_work_limit(self) -> int:
        """The limit set, 0 for none."""

    def solve_work(self) -> int:
        """The work count of the last solve."""

    def setup_work(self) -> int:
        """The last solve's work count before its first iteration's limit check."""

    def set_time_limit(self, seconds: float) -> None:
        """Wall-clock limit per solve; negative for none (the default)."""

    def set_verbose(self, verbose: bool) -> None:
        """Print the log; off by default."""

class BasisStorePick(enum.Enum):
    """Which stored basis starts a solve."""

    Latest = 0
    """The last one stored."""

    Nearest = 1
    """The one whose model is closest in costs, sides and bounds."""

class BasisStoreOptions:
    """Options of a BasisStore."""

    def __init__(self) -> None: ...

    @property
    def capacity(self) -> int:
        """Optimal bases kept per structure, the oldest evicted first."""

    @capacity.setter
    def capacity(self, arg: int, /) -> None: ...

    @property
    def pick(self) -> BasisStorePick:
        """Which stored basis starts the next member: Latest or Nearest."""

    @pick.setter
    def pick(self, arg: BasisStorePick, /) -> None: ...

    @property
    def guard_share(self) -> float:
        """
        A warm solve is capped at max(guard_floor, ceil(share * E)) iterations, E the family's mean cold iterations, and at max(guard_floor * W / E, ceil(share * W)) work, W their mean work; at either cap it is solved cold. share is guard_share, times guard_proven_factor where that applies. Must be 0 or more.
        """

    @guard_share.setter
    def guard_share(self, arg: float, /) -> None: ...

    @property
    def guard_floor(self) -> int:
        """The least cap on a warm solve, in iterations; see guard_share."""

    @guard_floor.setter
    def guard_floor(self, arg: int, /) -> None: ...

    @property
    def guard_proven_factor(self) -> float:
        """
        Multiplies guard_share for a family's first warm solve, while its warm solves end within their cap, and for one member after every guard_retry in a row that did not. Must be finite and 1 or more.
        """

    @guard_proven_factor.setter
    def guard_proven_factor(self, arg: float, /) -> None: ...

    @property
    def guard_retry(self) -> int:
        """
        With 0, misses alone never bring the larger share back, only a warm solve that ends within its cap. Must be 0 or more.
        """

    @guard_retry.setter
    def guard_retry(self, arg: int, /) -> None: ...

    @property
    def guard_presolve_growth(self) -> float:
        """
        A dropped start's member is presolved again for its cold solve when its LP has more than this factor times the rows or columns of the family's last one presolved without a start, for a member that ended Optimal, and the time limit has not passed. Must be 1 or more; infinity never does.
        """

    @guard_presolve_growth.setter
    def guard_presolve_growth(self, arg: float, /) -> None: ...

class BasisStoreResult:
    """The outcome of one BasisStore.solve call."""

    @property
    def result(self) -> LpResult:
        """
        The status, the iterations of every solve, and the objective: on the model as given when Optimal, else on the LP that was solved.
        """

    @property
    def primals(self) -> list[float]:
        """The optimal point, else empty."""

    @property
    def violation(self) -> float:
        """The largest violation of the model by ``primals``."""

    @property
    def key_matched(self) -> bool:
        """The store held a basis of this structure."""

    @property
    def warm_started(self) -> bool:
        """The solve started from a stored basis."""

    @property
    def guard_fired(self) -> bool:
        """The warm solve reached its cap, and the LP was solved cold."""

    @property
    def presolved(self) -> bool:
        """The LP was solved after presolve."""

    @property
    def presolved_again(self) -> bool:
        """The LP was presolved again for the cold solve."""

    @property
    def resolved_without_presolve(self) -> bool:
        """The LP was solved again without presolve."""

    @property
    def picked_age(self) -> int:
        """The age of the picked basis: 0 for the latest, -1 for none."""

    @property
    def pick_distance(self) -> float:
        """The distance of the picked basis's model."""

    @property
    def warm_iterations(self) -> int:
        """Iterations of the warm solve."""

    @property
    def cap(self) -> int:
        """The cap on the iterations of the warm solve."""

    @property
    def work(self) -> int:
        """The work count of every solve."""

    @property
    def warm_work(self) -> int:
        """The work count of the warm solve."""

    @property
    def work_cap(self) -> int:
        """The cap on the work of the warm solve, 0 for none."""

    @property
    def work_cap_fired(self) -> bool:
        """The warm solve reached its work cap before its iteration cap."""

    @property
    def warm_setup_work(self) -> int:
        """The work of the warm solve before its first iteration."""

    @property
    def warm_skipped(self) -> bool:
        """A basis was there but not tried, as its setup alone takes the cap."""

    @property
    def start_basics_kept(self) -> int:
        """Basic entries of the stored basis that were used."""

    @property
    def start_basics_dropped(self) -> int:
        """Basic entries of the stored basis that were not used."""

class BasisStore:
    """
    An opt-in store of optimal bases for repeated solves of LPs of one structure: same dimensions, sparsity pattern, and bound and side types, with costs, sides and finite bounds that move.
    """

    def __init__(self, options: BasisStoreOptions = ...) -> None:
        """
        Raises ValueError when options.guard_share or guard_retry is negative, or guard_proven_factor is below 1 or not finite, or guard_presolve_growth is below 1 or NaN.
        """

    def solve(self, problem: LpProblem, iteration_limit: int = 2147483647, time_limit: float = -1.0) -> BasisStoreResult:
        """
        Solve the LP relaxation of ``problem`` with the dual simplex, warm from a stored basis of its structure if there is one, and store its optimal basis. iteration_limit holds per solve, time_limit (negative for none) for the call. Raises ValueError on mismatched array lengths, semi-continuous columns, SOS or indicators.
        """

    @staticmethod
    def structure_key(problem: LpProblem) -> int:
        """The key under which the bases of models like ``problem`` are stored."""

    def size(self, key: int) -> int:
        """Bases stored under ``key``."""

    def num_keys(self) -> int:
        """The number of structures in the store."""

    def clear(self) -> None:
        """Forget every basis."""

    def options(self) -> BasisStoreOptions:
        """
        A copy of the store's options; changing it changes nothing in the store.
        """

class ModelFormat(enum.Enum):
    """The format of a model file."""

    Auto = 0
    """By the name: LP if it ends in .lp, before any .gz or .bz2, else MPS."""

    Mps = 1

    Lp = 2

class ModelFormatError(ValueError):
    """The file is not in the format it was read as."""

def read_model(filename: str, format: ModelFormat = ModelFormat.Auto) -> LpProblem:
    """
    Read a model from disk. With format=Auto the reader is chosen from the file extension (.lp is CPLEX LP, anything else MPS, past any .gz/.bz2 suffix). Raises ModelFormatError when the file is not in that format.
    """

def read_mps(filename: str) -> LpProblem:
    """
    Read an MPS model from disk. Raises ModelFormatError when the file is not MPS.
    """

def read_lp(filename: str) -> LpProblem:
    """
    Read a CPLEX LP model from disk. Raises ModelFormatError when the file is not LP.
    """

def write_mps(filename: str, problem: LpProblem) -> None:
    """Write a model to MPS format."""

class MipPreRootStats:
    """
    Counters of the heuristics that run before the root LP: feasibility jump (fj), fix-propagate-repair (fpr), local search (local_mip) and those that use a few LP iterations (lp_light).
    """

    @property
    def enabled(self) -> bool: ...

    @property
    def lp_light_enabled(self) -> bool: ...

    @property
    def lp_light_available(self) -> bool: ...

    @property
    def portfolio_enabled(self) -> bool: ...

    @property
    def rounds(self) -> int: ...

    @property
    def calls(self) -> int: ...

    @property
    def improvements(self) -> int: ...

    @property
    def feasible_found(self) -> int: ...

    @property
    def early_stops(self) -> int: ...

    @property
    def portfolio_epochs(self) -> int: ...

    @property
    def portfolio_wins(self) -> int: ...

    @property
    def portfolio_stagnant(self) -> int: ...

    @property
    def fj_calls(self) -> int: ...

    @property
    def fpr_calls(self) -> int: ...

    @property
    def local_mip_calls(self) -> int: ...

    @property
    def lp_light_calls(self) -> int: ...

    @property
    def lp_light_fpr_calls(self) -> int: ...

    @property
    def lp_light_diving_calls(self) -> int: ...

    @property
    def fj_improvements(self) -> int: ...

    @property
    def fpr_improvements(self) -> int: ...

    @property
    def local_mip_improvements(self) -> int: ...

    @property
    def lp_light_fpr_improvements(self) -> int: ...

    @property
    def lp_light_diving_improvements(self) -> int: ...

    @property
    def lp_light_lp_solves(self) -> int: ...

    @property
    def lp_light_lp_iterations(self) -> int: ...

    @property
    def work_units(self) -> float: ...

    @property
    def lp_light_lp_work(self) -> float: ...

    @property
    def fj_reward(self) -> float: ...

    @property
    def fpr_reward(self) -> float: ...

    @property
    def local_mip_reward(self) -> float: ...

    @property
    def lp_light_fpr_reward(self) -> float: ...

    @property
    def lp_light_diving_reward(self) -> float: ...

    @property
    def effort_scale_final(self) -> float: ...

    @property
    def time_seconds(self) -> float: ...

    @property
    def time_to_first_feasible(self) -> float: ...

    @property
    def incumbent_at_root(self) -> float: ...

class MipResult:
    """The outcome of a MIP solve."""

    @property
    def status(self) -> Status:
        """How the solve ended."""

    @property
    def objective(self) -> float:
        """The objective value of the best point, in the model's own sense."""

    @property
    def best_bound(self) -> float:
        """The bound proven on the optimum."""

    @property
    def gap(self) -> float:
        """The relative gap between ``objective`` and ``best_bound``."""

    @property
    def nodes(self) -> int:
        """Nodes of the search tree."""

    @property
    def lp_iterations(self) -> int:
        """Iterations of every LP."""

    @property
    def work_units(self) -> float:
        """The work done, a measure that does not depend on the machine's speed."""

    @property
    def time_seconds(self) -> float:
        """Wall-clock seconds."""

    @property
    def solution(self) -> list[float]:
        """The value of each column in the best point; empty without one."""

class MipSolver:
    """
    The branch-and-cut solver. A setter does what the option of mipx-solve it names does, with the same default; the options page has them all.
    """

    def __init__(self) -> None: ...

    def set_sos1_native_branching(self, enabled: bool) -> None:
        """The option ``--sos1-native-branching``, for the next load."""

    def set_sos2_adjacent_intervals(self, enabled: bool) -> None:
        """The option ``--sos2-adjacent-intervals``, for the next load."""

    def set_sos2_native_branching(self, enabled: bool) -> None:
        """
        The option ``--sos2-native-branching``, for the next load. Overrides set_sos2_adjacent_intervals.
        """

    def set_sos2_propagation(self, enabled: bool) -> None:
        """The option ``--sos2-propagation``."""

    def load(self, problem: LpProblem) -> None:
        """Load a copy of ``problem``."""

    def solve(self) -> MipResult:
        """Solve the loaded model."""

    def set_node_limit(self, limit: int) -> None:
        """
        The option ``--node-limit``: most nodes of the search tree; 10000000 by default.
        """

    def set_time_limit(self, seconds: float | None) -> None:
        """
        The option ``--time-limit``: wall-clock limit in seconds. None, the default, is 3600 on a MIP and no limit on an LP.
        """

    def set_gap_tolerance(self, tol: float) -> None:
        """
        The option ``--gap-tol``: the relative gap at which the search stops; 1e-4 by default.
        """

    def set_verbose(self, verbose: bool) -> None:
        """The option ``--verbose``: print the log; on by default."""

    def set_presolve(self, enabled: bool) -> None:
        """The option ``--presolve``."""

    def set_lp_folding(self, enabled: bool) -> None:
        """The option ``--lp-folding``; on by default. No effect on a MIP."""

    def set_cuts_enabled(self, enabled: bool) -> None:
        """The option ``--cuts``."""

    def set_tree_cuts_enabled(self, enabled: bool) -> None:
        """The option ``--tree-cuts``."""

    def set_tree_cut_propagation_enabled(self, enabled: bool) -> None:
        """The option ``--tree-cut-propagation``."""

    def set_root_cut_recheck(self, enabled: bool) -> None:
        """The option ``--root-cut-recheck``."""

    def set_root_cut_orthogonal_selection(self, enabled: bool) -> None:
        """The option ``--root-cut-orthogonal-selection``."""

    def set_root_cut_retry_backoff(self, enabled: bool) -> None:
        """The option ``--root-cut-retry-backoff``."""

    def set_root_cut_propagation_enabled(self, enabled: bool) -> None:
        """The option ``--root-cut-propagation``."""

    def set_root_cut_inference_enabled(self, enabled: bool) -> None:
        """The option ``--root-cut-inference``."""

    def set_root_inactive_cut_propagation_enabled(self, enabled: bool) -> None:
        """The option ``--root-inactive-cut-propagation``."""

    def set_root_cutoff_feedback_enabled(self, enabled: bool) -> None:
        """The option ``--root-cutoff-feedback``."""

    def set_propagation_scheduler_enabled(self, enabled: bool) -> None:
        """The option ``--propagation-scheduler``."""

    def set_root_cut_propagation_row_budget(self, visits: int) -> None:
        """The option ``--root-cut-propagation-row-budget``."""

    def set_root_flow_cover_enabled(self, enabled: bool) -> None:
        """The option ``--root-flow-cover``."""

    def set_root_aggregate_cuts(self, enabled: bool) -> None:
        """The option ``--root-aggregate-cuts``."""

    def set_num_threads(self, threads: int) -> None:
        """
        The option ``--threads``: threads of the search; 1 by default. The package is built without parallel search, so leave it at 1.
        """

    def set_root_lp_policy(self, policy: RootLpPolicy) -> None:
        """
        The method that solves a MIP's root LP: the options ``--dual``, the default, ``--barrier``, ``--pdlp`` and ``--concurrent-root``. An LP is solved by the dual simplex.
        """

    def set_parallel_mode(self, mode: ParallelMode) -> None:
        """The option ``--parallel-mode``."""

    def set_heuristic_mode(self, mode: HeuristicRuntimeMode) -> None:
        """As set_parallel_mode, under an older name."""

    def set_heuristic_seed(self, seed: int) -> None:
        """
        The option ``--seed``: the random seed of the heuristics; 1 by default.
        """

    def set_root_feasibility_jump_restarts(self, restarts: int) -> None:
        """The option ``--root-feasjump-restarts``."""

    def set_root_lp_rounding_iter_limit(self, iterations: int) -> None:
        """The option ``--root-lp-rounding-iterations``."""

    def set_pre_root_feasibility_jump_enabled(self, enabled: bool) -> None:
        """The option ``--pre-root-fj``."""

    def set_pre_root_feasibility_jump_fresh_retries(self, retries: int) -> None:
        """The option ``--pre-root-fj-fresh-retries``."""

    def set_pre_root_feasibility_jump_fresh_work(self, per_nonzero: int) -> None:
        """The option ``--pre-root-fj-fresh-work``."""

    def set_pre_root_feasibility_jump_objective_work(self, per_nonzero: int) -> None:
        """The option ``--pre-root-fj-objective-work``."""

    def set_pre_root_local_mip_enabled(self, enabled: bool) -> None:
        """The option ``--pre-root-local-mip``."""

    def set_pre_root_local_mip_work(self, millions: int) -> None:
        """The option ``--pre-root-local-mip-work``."""

    def set_pre_root_local_mip_improve(self, enabled: bool) -> None:
        """The option ``--pre-root-local-mip-improve``."""

    def set_pre_root_set_search_enabled(self, enabled: bool) -> None:
        """The option ``--pre-root-set-search``."""

    def set_pre_root_set_search_work(self, millions: int) -> None:
        """The option ``--pre-root-set-search-work``."""

    def set_gpu_improve_enabled(self, enabled: bool) -> None:
        """The option ``--gpu-improve``."""

    def set_gpu_improve_lp_points_enabled(self, enabled: bool) -> None:
        """The option ``--gpu-improve-lp-points``."""

    def set_gpu_improve_repeatable(self, enabled: bool) -> None:
        """The option ``--gpu-improve-repeatable``."""

    def set_feasibility_jump_before_presolve(self, enabled: bool) -> None:
        """The option ``--loaded-fj``."""

    def set_pre_root_lpfree_enabled(self, enabled: bool) -> None:
        """The option ``--pre-root-lpfree``."""

    def set_pre_root_lplight_enabled(self, enabled: bool) -> None:
        """The option ``--pre-root-lplight``."""

    def set_pre_root_portfolio_enabled(self, enabled: bool) -> None:
        """The option ``--pre-root-portfolio``."""

    def set_search_profile(self, profile: SearchProfile) -> None:
        """
        The options ``--search-stable``, ``--search-default`` and ``--search-aggressive``. By default Default on one thread, else Aggressive.
        """

    def has_lplight_capability(self) -> bool:
        """Whether this build has the heuristics of set_pre_root_lplight_enabled."""

    def get_pre_root_stats(self) -> MipPreRootStats:
        """Counters of the last solve's heuristics before the root LP."""

def solve_file(filename: str, node_limit: int = 10000000, time_limit: float | None = None, gap_tolerance: float = 0.0001, verbose: bool = False, presolve: bool = True, cuts: bool = True, threads: int = 1, heuristic_mode: HeuristicRuntimeMode = HeuristicRuntimeMode.Deterministic, heuristic_seed: int = 1, format: ModelFormat = ModelFormat.Auto, sos2_adjacent_intervals: bool = False, sos2_native_branching: bool = False, sos2_propagation: bool = False, sos1_native_branching: bool = False) -> MipResult:
    """
    Read a model file (see read_model) and solve it as mipx-solve does, without the log. The arguments are as the setters of MipSolver; time_limit=None is 3600 seconds on a MIP and no limit on an LP.
    """

def solve_mps(filename: str, node_limit: int = 10000000, time_limit: float | None = None, gap_tolerance: float = 0.0001, verbose: bool = False, presolve: bool = True, cuts: bool = True, threads: int = 1, heuristic_mode: HeuristicRuntimeMode = HeuristicRuntimeMode.Deterministic, heuristic_seed: int = 1, format: ModelFormat = ModelFormat.Auto, sos2_adjacent_intervals: bool = False, sos2_native_branching: bool = False, sos2_propagation: bool = False, sos1_native_branching: bool = False) -> MipResult:
    """Alias of solve_file, kept for compatibility."""
