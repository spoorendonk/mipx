#pragma once

#include "../option.h"
#include "mipx/io.h"
#include "mipx/mip_solver.h"

#include <cmath>

namespace mipx::cli {

struct GeneralOptions : OptionGroup {
    GeneralOptions() : OptionGroup("General") {}

    // The parser answers these two before it reads any other.
    Action help{*this, {"-h, --help", "Print this text"}, [] {}};
    Action version{*this, {"--version", "Print the version"}, [] {}};
    Option<ModelFormat> model_format{
        *this,
        {"--format",
         "Format of the model file. auto reads LP if the name ends in .lp, before any .gz or "
         ".bz2, else MPS"},
        choice<ModelFormat>(
            {{"auto", ModelFormat::Auto}, {"mps", ModelFormat::Mps}, {"lp", ModelFormat::Lp}}),
        ModelFormat::Auto};
    /// Negative is none on an LP and the solver's default on a MIP.
    Option<Real> time_limit{
        *this,
        {"--time-limit", "Limit in seconds of --clock",
         showValue(defaultsOf<MipSolver>().getTimeLimit()) + " on a MIP, none on an LP"},
        lenientNumber("S"),
        -1.0,
        [](MipSolver& solver, Real seconds) {
            if (seconds >= 0.0) {
                solver.setTimeLimit(seconds);
            }
        }};
    /// mipx::SolveClock on CPU time.
    Option<bool> cpu_clock{
        *this,
        {"--clock",
         "Clock of every time limit and logged time. cpu is the process's CPU time, summed "
         "over its threads, which a loaded machine does not run up; GPU work is not in it"},
        choice<bool>({{"wall", false}, {"cpu", true}}),
        false};
    Option<Int> num_threads{
        *this,
        {"--threads", "Threads of the MIP search, and of the BLAS of an LP's barrier"},
        lenientInteger("N"),
        1,
        &MipSolver::setNumThreads};
    Option<Real> gap_tol{*this,
                         {"--gap-tol", "Relative optimality gap at which a MIP is solved"},
                         lenientNumber("G"),
                         1e-4,
                         &MipSolver::setGapTolerance};
    Option<Int> node_limit{*this,
                           {"--node-limit", "Branch-and-bound nodes"},
                           lenientInteger("N"),
                           MipSolver::kDefaultNodeLimit,
                           &MipSolver::setNodeLimit};
    Option<Real> objective_cutoff{
        *this,
        {"--objective-cutoff",
         "Look only for points of a MIP strictly better than V. Infeasible then means none is "
         "better by more than the gap tolerance, not that the MIP has none",
         "none"},
        number(
            "V", [](Real value) { return std::isfinite(value); },
            "Invalid {name} value: {value} (expected a finite number)"),
        kUnset,
        &MipSolver::setObjectiveCutoff};
    Option<std::uint64_t> heuristic_seed{*this,
                                         {"--seed", "Seed of the heuristics and of ties"},
                                         lenientUnsigned("N"),
                                         1,
                                         &MipSolver::setHeuristicSeed};
    Option<bool> relax_integrality{
        *this, {"--relax-integrality", "Solve the LP relaxation of a MIP"}, false};
    Option<bool> verbose{
        *this,
        {"--verbose, --quiet", "Print the progress of the solve, or only its result", "verbose"},
        true,
        &MipSolver::setVerbose};
    /// Empty: none is written.
    Option<std::string> solution_file{
        *this,
        {"--write-solution",
         "Write the status, the objective and a \"name value\" line per column"},
        word("FILE"),
        ""};
};

}  // namespace mipx::cli
