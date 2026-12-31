#include "../io/file_suffix.h"
#include "help.h"
#include "mipx/io.h"
#include "mipx/logger.h"
#include "mipx/solve_clock.h"
#include "options.h"
#include "solve_lp.h"
#include "solve_mip.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

namespace mipx::cli {

namespace {

/// The kPresolveRules that are `on` in `options` and not in
/// `defaults`, space-separated; empty when none is. Without `lp_only_rules`,
/// those that only run on LPs are left out.
std::string formatPresolveRuleFlags(const PresolveOptions& options, const PresolveOptions& defaults,
                                    bool on, bool lp_only_rules) {
    std::string out;
    for (const auto& rule : kPresolveRules) {
        if (options.*rule.option == on && defaults.*rule.option != on &&
            (lp_only_rules || !rule.lp_only)) {
            if (!out.empty()) {
                out += ' ';
            }
            out += rule.flag;
        }
    }
    return out;
}

/// What the options say together, checked after the last. A warning is printed
/// here, an error returned.
std::expected<void, Refusal> checkTogether(const CliOptions& o) {
    // Only what was given by hand: these are on by default, and the solver leaves
    // them out by itself where they do not apply.
    if (o.branching.probe_until_best_reliable.given() && *o.branching.probe_until_best_reliable &&
        !*o.branching.strong_branch_lp_budget) {
        return std::unexpected(
            Refusal{"Error: --probe-until-best-reliable needs --strong-branch-lp-budget"});
    }
    if ((*o.branching.probe_every_unreliable || *o.branching.probe_rivals) &&
        !*o.branching.strong_branch_lp_budget) {
        return std::unexpected(Refusal{
            std::string("Error: ") +
            (*o.branching.probe_every_unreliable ? "--probe-every-unreliable" : "--probe-rivals") +
            " needs --strong-branch-lp-budget"});
    }
    if (*o.dual_simplex.lazy_rows && *o.dual_simplex.sifting) {
        return std::unexpected(Refusal{"Error: --lazy-rows and --sifting cannot be combined"});
    }
    const Int num_threads = *o.general.num_threads;
    const Int search_threads = MipSolver::searchThreads(num_threads);
    // The solver ignores it there: re-adding removed cuts at nodes keeps node
    // bases valid only while one LP appends every global row (#766, #770).
    if (o.cuts.root_cut_removal.given() && *o.cuts.root_cut_removal && search_threads > 1) {
        std::fprintf(stderr,
                     "Warning: --root-cut-removal applies to one thread only; "
                     "ignored with --threads %d\n",
                     num_threads);
    }
    if (o.cuts.node_tableau_cuts.given() && *o.cuts.node_tableau_cuts && !*o.cuts.node_cuts) {
        std::fprintf(stderr, "Warning: --node-tableau-cuts is ignored without --node-cuts\n");
    }
    if (o.cuts.node_cuts.given() && *o.cuts.node_cuts && search_threads > 1) {
        std::fprintf(stderr,
                     "Warning: --node-cuts applies to one thread only; "
                     "ignored with --threads %d\n",
                     num_threads);
    }
    return {};
}

/// Empty the solution file before the solve, so a run that stops early (an
/// exception, a caller's timeout) leaves no earlier run's point behind, and a
/// path that cannot be written fails at once rather than after the solve.
std::expected<void, Refusal> emptySolutionFile(const std::string& model_file,
                                               const std::string& solution_file) {
    // Emptying the model's own file would destroy the input.
    std::error_code same_error;
    if (std::filesystem::equivalent(model_file, solution_file, same_error)) {
        return std::unexpected(
            Refusal{"Error: --write-solution names the model file " + solution_file});
    }
    FILE* out = std::fopen(solution_file.c_str(), "w");
    if (out == nullptr || std::fclose(out) != 0) {
        return std::unexpected(Refusal{"Error: cannot write the solution to " + solution_file});
    }
    return {};
}

/// The model file, read and relaxed as asked; nothing once the error is printed.
std::optional<LpProblem> readProblem(const CliOptions& o) {
    const std::string& filename = o.filename;
    const ModelFormat model_format = *o.general.model_format;
    LpProblem lp;
    try {
        lp = readModel(filename, model_format);
    } catch (const ModelFormatError& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        // A compressed LP file is the one format error --format cannot
        // fix: neither reader takes it, and the error already says to
        // decompress the file.
        const bool compressed_lp =
            detectModelFormat(filename) == ModelFormat::Lp &&
            io_detail::stripCompressionSuffix(filename).size() != filename.size();
        if (model_format == ModelFormat::Auto && !compressed_lp) {
            // Only worth saying when the reader was guessed from the
            // extension. Spelled out in full because the model file has to be
            // the first argument -- "--format lp model.lp" is rejected with
            // "Unknown argument: lp", so a bare flag name would send the user
            // straight into that.
            std::fprintf(stderr,
                         "Hint: force a reader with "
                         "'mipx-solve %s --format mps|lp' "
                         "(the model file must come first).\n",
                         filename.c_str());
        }
        return std::nullopt;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return std::nullopt;
    }
    if (*o.general.relax_integrality) {
        for (auto& t : lp.col_type) {
            t = VarType::Continuous;
        }
        // Dropping SOS and indicator constraints relaxes the model as
        // well; kept, they would send it back to the MIP solver.
        lp.sos_constraints.clear();
        lp.indicator_constraints.clear();
    }
    return lp;
}

/// The presolve options of the solve, those that differ from its defaults
/// printed.
PresolveOptions presolveOptions(const CliOptions& o, bool is_mip, const BarrierOptions& barrier,
                                Logger& log) {
    const PresolveOptions presolve_defaults =
        presolveDefaults(is_mip, o.method.lp_mode, barrierMayUseGpu(barrier));
    PresolveOptions presolve_opts = presolve_defaults;
    o.applyTo(presolve_opts);
    if (is_mip && o.presolve.presolve_aggregator_refusals.given()) {
        presolve_opts.aggregator_fill_refusals = *o.presolve.presolve_aggregator_refusals;
    }
    if (const Real time_limit = *o.general.time_limit; time_limit >= 0.0) {
        // HiGHS's factorization budget for dependent equations, as
        // PresolveOptions asks of a caller with a time limit.
        presolve_opts.dependent_equations_time_limit =
            std::max(1.0, std::min(0.01 * time_limit, 100.0));
    }
    if (*o.presolve.presolve && *o.general.verbose) {
        if (const auto rules =
                formatPresolveRuleFlags(presolve_opts, presolve_defaults, true, true);
            !rules.empty()) {
            log.log("Presolve opt-in rules: %s\n", rules.c_str());
        }
        // Switching an LP-only default rule off changes nothing on a MIP.
        if (const auto rules =
                formatPresolveRuleFlags(presolve_opts, presolve_defaults, false, !is_mip);
            !rules.empty()) {
            log.log("Presolve default rules off: %s\n", rules.c_str());
        }
    }
    return presolve_opts;
}

int solve(const CliOptions& o, const LpProblem& lp) {
    Logger log;
    // SOS and indicator constraints on continuous columns still make a MIP:
    // MipSolver linearizes them with binaries, where the LP path would drop
    // them (#254).
    const bool is_mip = isMip(lp);
    if (o.general.objective_cutoff.given() && !is_mip) {
        std::fprintf(stderr, "Error: --objective-cutoff needs a MIP\n");
        return 1;
    }
    BarrierOptions barrier;
    o.applyTo(barrier);
    barrier.algorithm = o.barrier.algorithm(*o.pdlp.gpu);
    const PresolveOptions presolve = presolveOptions(o, is_mip, barrier, log);
    return is_mip ? solveMip(o, lp, presolve, log) : solveLp(o, lp, presolve, barrier, log);
}

int refuse(const Refusal& refusal) {
    std::fprintf(stderr, "%s\n", refusal.text.c_str());
    return refusal.exit_code;
}

int run(std::span<const char* const> args) {
    CliOptions o;
    if (args.empty()) {
        printHelp(stdout, o);
        return 1;
    }
    for (const std::string_view arg : args) {
        if (arg == "--help" || arg == "-h") {
            printHelp(stdout, o);
            return 0;
        }
        if (arg == "--version") {
            std::printf("mipx-solve %s\n", MIPX_VERSION);
            return 0;
        }
    }
    o.filename = args.front();
    if (auto done = o.parse(args.subspan(1)); !done) {
        return refuse(done.error());
    }
    if (auto done = checkTogether(o); !done) {
        return refuse(done.error());
    }
    if (!(*o.general.solution_file).empty()) {
        if (auto done = emptySolutionFile(o.filename, *o.general.solution_file); !done) {
            return refuse(done.error());
        }
    }
    SolveClock::useCpuTime(*o.general.cpu_clock);
    try {
        const std::optional<LpProblem> lp = readProblem(o);
        return lp ? solve(o, *lp) : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}

}  // namespace

}  // namespace mipx::cli

int main(int argc, char* argv[]) {
    return mipx::cli::run(std::span<const char* const>(argv, static_cast<std::size_t>(argc))
                              .subspan(argc > 0 ? 1 : 0));
}
