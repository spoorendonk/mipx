// mipx-lpseq-replay: replay an LP sequence on mipx's LP solvers and check
// each solve against its recorded objective (#267). See lpseq_format.h and
// tests/perf/README.md for the format.
//
// Arms: dual-warm keeps one DualSimplexSolver and applies the ops to it (its
// basis carries over); dual-cold, barrier, barrier-hsd and pdlp load the LP
// afresh for each solve. A coeffs op, which LpSolver has no call for, makes dual-warm
// reload the LP at that point, keeping its basis (counted as a reload).
//
// Output: one CSV line per (solve, arm) on stdout, or to --csv FILE:
//   seq,arm,status,objective,recorded,rel_err,iterations,seconds,reloaded
// --dual-stats-csv FILE writes pivot counts for the dual arms separately.
// --edit-csv FILE times dual-warm's edit calls per op (#442):
//   after,arm,op,items,basic,seconds
// and with --edit-dual-infeas the dual infeasibility after each (#784):
//   after,arm,op,items,basic,seconds,repairs,dual_inf,dual_inf_sum
// --work-csv FILE writes the dual arms' solve seconds by phase (#662) and
// their DSE-to-Devex fallbacks by reason (#665).
// --path-csv FILE writes each dual solve's path: pivots by algorithm, the
// perturbations and clean-ups, the pricing it started on (#773).
// Exit 0 when every solve of every arm matches the recorded status and
// objective (relative to max(1, |recorded|), within --rel-tol, 1e-6, or for
// pdlp --pdlp-rel-tol, 1e-4), 1 when one does not, 2 on a usage or format
// error.

#include "lpseq_format.h"
#include "lpseq_mirror.h"
#include "mipx/barrier.h"
#include "mipx/dual_simplex.h"
#include "mipx/dual_simplex_option_names.h"
#include "mipx/io.h"
#include "mipx/lp_problem.h"
#include "mipx/pdlp.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace mipx;

namespace {

enum class ArmKind { DualWarm, DualCold, Barrier, BarrierHsd, Pdlp };

struct Arm {
    ArmKind kind;
    std::string name;
    std::unique_ptr<DualSimplexSolver> warm;  // DualWarm only
    bool stale = false;                       // a coeffs op since its last solve
    bool devex_next = false;                  // --path-csv: its next solve starts on Devex
};

struct Options {
    std::string dir;
    std::vector<ArmKind> arms;
    bool primal_devex = DualSimplexOptions{}.enable_primal_devex;
    bool primal_bound_perturbation = false;
    // --dual-keep-basis-on-row-removal (#519) and its --no- form; the
    // library's default (on since #776) unless set.
    bool keep_basis_on_row_removal = DualSimplexOptions{}.keep_basis_on_row_removal;
    // CPU factor for both barrier arms (--barrier-ne); Auto, the solver's
    // default, unless set.
    BarrierAlgorithm barrier_algorithm = BarrierAlgorithm::Auto;
    Real rel_tol = 1e-6;
    Real pdlp_rel_tol = 1e-4;
    std::string csv;
    std::string dual_stats_csv;
    std::string refactor_csv;
    std::string edit_csv;
    bool edit_dual_infeas = false;  // --edit-dual-infeas (#784)
    std::string work_csv;
    std::string path_csv;
    PricingStrategy pricing = DualSimplexOptions{}.pricing;  // --pricing (#662)
    // --warm-box-phase1 (#664), --warm-exact-dse-init (#774), and their
    // --no- forms; the library's defaults unless set.
    bool warm_box_phase1 = DualSimplexOptions{}.warm_box_phase1;
    bool warm_exact_dse_init = DualSimplexOptions{}.warm_exact_dse_init;
    // DSE weight handling (#665): --dse-retain-weights, --dse-exact-pivot-weight,
    // --dse-exact-init, --dse-fallback cost|highs, and --no-dse-retain-weights,
    // --no-dse-exact-pivot-weight for the defaults before #666.
    DseFallbackRule dse_fallback_rule = DualSimplexOptions{}.dse_fallback_rule;
    bool dse_retain_weights = DualSimplexOptions{}.retain_dse_weights;
    bool dse_exact_pivot_weight = DualSimplexOptions{}.dse_exact_pivot_weight;
    bool dse_exact_init = false;
    // --auto-dse-each-solve / --no-auto-dse-each-solve (#775).
    bool auto_dse_each_solve = DualSimplexOptions{}.auto_dse_each_solve;
    // --dual-option NAME=VALUE (#779): any DualSimplexOptions field by its
    // name, applied in order over the flags above.
    std::vector<std::string> dual_option_assignments;
};

// --work-csv: a dual arm's solve time by phase (#662), the seconds of
// DualSimplexSolver::ActualWorkStats under actual_work_times, one column per
// phase in its order, named as ActualWorkStats::name gives it, then the
// iteration of the solve's first DSE-to-Devex fallback (-1 for none), the
// solve's fallbacks by reason (DualSimplexSolver::DseFallbackStats, #665) and
// its exact DSE weight initializations (DualSimplexSolver::DseInitStats, #829).
void writeWorkHeader(std::ostream& out) {
    using W = DualSimplexSolver::ActualWorkStats;
    out << "seq,arm,iterations";
    for (std::size_t p = 0; p < W::kNumPhases; ++p) {
        std::string n = W::name(p);
        std::ranges::replace(n, ' ', '_');
        std::ranges::transform(n, n.begin(), [](unsigned char c) { return std::tolower(c); });
        out << ',' << n << "_s";
    }
    out << ",dse_fallback_iteration,dse_fallbacks_cost,dse_fallbacks_degenerate,"
           "dse_fallbacks_density,dse_fallbacks_weight_error,"
           "dse_exact_inits,dse_init_rows,dse_init_kept_rows\n";
}

void writeWorkRow(std::ostream& out, const std::string& seq, const std::string& arm, Int iterations,
                  const DualSimplexSolver& dual) {
    out << seq << ',' << arm << ',' << iterations;
    for (const auto& e : dual.getActualWorkStats().phase) {
        out << ',' << e.seconds;
    }
    const auto& fb = dual.getDseFallbackStats();
    out << ',' << fb.first_fallback_iteration << ',' << fb.cost << ',' << fb.degenerate << ','
        << fb.density << ',' << fb.weight_error;
    const auto& init = dual.getDseInitStats();
    out << ',' << init.exact_inits << ',' << init.computed_rows << ',' << init.kept_rows << '\n';
}

// --refactor-csv: a dual arm's factorizations of one solve by trigger (#517),
// DualSimplexSolver::RefactorStats in its field order. cold_start is 1 when a
// pass started from a crash basis (a dual-warm solve's cold retry included).
constexpr auto kRefactorCsvHeader =
    "seq,arm,iterations,cold_start,start,update_limit,update_cost,update_work,growth,ft_unstable,"
    "pivot_rejected,pivot_mismatch,empty_ratio_test,no_bfrt_group,ray_guard,singular_recovery,"
    "degenerate_stall,bfrt_high_flip,stall_restart,cold_restore,unscaled_cleanup,edits\n";

void writeRefactorRow(std::ostream& out, const std::string& seq, const std::string& arm,
                      Int iterations, const DualSimplexSolver& dual) {
    const auto& r = dual.getRefactorStats();
    out << seq << ',' << arm << ',' << iterations << ','
        << (dual.basisStartStats().cold_start ? 1 : 0) << ',' << r.start << ',' << r.update_limit
        << ',' << r.update_cost << ',' << r.update_work << ',' << r.growth << ',' << r.ft_unstable
        << ',' << r.pivot_rejected << ',' << r.pivot_mismatch << ',' << r.empty_ratio_test << ','
        << r.no_bfrt_group << ',' << r.ray_guard << ',' << r.singular_recovery << ','
        << r.degenerate_stall << ',' << r.bfrt_high_flip << ',' << r.stall_restart << ','
        << r.cold_restore << ',' << r.unscaled_cleanup << ',' << r.edits << '\n';
}

// --path-csv: a dual arm's path through one solve (#773), to set a warm
// re-solve beside a cold one and beside HiGHS's phase counts. added_columns
// counts the columns added since the solve before it. devex_at_entry is the
// replay's inference, not a state the solver reports: once Auto pricing
// falls back to Devex (or switches back to DSE after a Devex stall, which
// ends on Devex), the solver starts each later solve on Devex until a solve
// starts cold (DualSimplexSolver::solveFromCurrentBasis, setupInitialBasis),
// unless auto_dse_each_solve starts it on DSE (dse_solve_restarts, #775).
// The rest is DegeneracyStats and DseFallbackStats of the solve, then
// BasisStartStats' way from a warm verdict to the cold retry (#804).
constexpr auto kPathCsvHeader =
    "seq,arm,iterations,added_columns,cold_start,devex_at_entry,dual_pivots,primal_pivots,"
    "retry_iterations,box_phase1_iterations,dual_degenerate_pivots,primal_degenerate_pivots,"
    "cost_perturbed,cost_shifted_columns,stall_cost_perturbations,cost_perturbation_removals,"
    "first_cost_perturbation_removal,cleanup_phases,final_dual_pricings,first_final_dual_pricing,"
    "bound_flips,dse_fallbacks,first_fallback_iteration,devex_stall_switches,dse_solve_restarts,"
    "reach_only_cleanup,cold_fallback,fallback_warm_iterations\n";

// Writes the row and returns whether the solver's next solve starts on Devex.
bool writePathRow(std::ostream& out, const std::string& seq, const std::string& arm, Int iterations,
                  std::size_t added_columns, bool forced_devex, bool fallback_carried,
                  const DualSimplexSolver& dual) {
    const auto& d = dual.getDegeneracyStats();
    const auto& fb = dual.getDseFallbackStats();
    const auto start = dual.basisStartStats();
    const bool cold = start.cold_start;
    const Int fallbacks = fb.cost + fb.degenerate + fb.density + fb.weight_error;
    // A cold start clears a carried fallback, and so does a call that
    // auto_dse_each_solve starts on DSE, so only forced Devex remains.
    const bool carried = fallback_carried && !cold && fb.dse_solve_restarts == 0;
    const bool devex_at_entry = forced_devex || carried;
    out << seq << ',' << arm << ',' << iterations << ',' << added_columns << ',' << (cold ? 1 : 0)
        << ',' << (devex_at_entry ? 1 : 0) << ',' << d.dual_pivots << ',' << d.primal_pivots << ','
        << d.retry_iterations << ',' << d.box_phase1_iterations << ',' << d.dual_degenerate_pivots
        << ',' << d.primal_degenerate_pivots << ',' << (d.cost_perturbed ? 1 : 0) << ','
        << d.cost_shifted_columns << ',' << d.stall_cost_perturbations << ','
        << d.cost_perturbation_removals << ',' << d.first_cost_perturbation_removal << ','
        << d.cleanup_phases << ',' << d.final_dual_pricings << ',' << d.first_final_dual_pricing
        << ',' << d.bound_flips << ',' << fallbacks << ',' << fb.first_fallback_iteration << ','
        << fb.devex_stall_switches << ',' << fb.dse_solve_restarts << ','
        << (start.reach_only_cleanup ? 1 : 0) << ',' << (start.cold_fallback ? 1 : 0) << ','
        << start.fallback_warm_iterations << '\n';
    return carried || fallbacks > 0 || fb.devex_stall_switches > 0;
}

DualSimplexOptions dualOptions(const Options& o) {
    DualSimplexOptions d;
    d.enable_primal_devex = o.primal_devex;
    d.enable_primal_bound_perturbation = o.primal_bound_perturbation;
    d.keep_basis_on_row_removal = o.keep_basis_on_row_removal;
    // --pricing leaves the ratio test alone: the BFRT mode, whose unset value
    // follows `pricing`, keeps what the default rule gives it. The logical
    // jitter still follows `pricing`: pure DSE's guard against cycling
    // (#642), part of that rule.
    d.enable_bfrt = d.bfrtEnabled();
    d.enable_adaptive_bfrt = d.adaptiveBfrtEnabled();
    d.pricing = o.pricing;
    d.warm_box_phase1 = o.warm_box_phase1;
    d.warm_exact_dse_init = o.warm_exact_dse_init;
    d.retain_dse_weights = o.dse_retain_weights;
    d.dse_exact_pivot_weight = o.dse_exact_pivot_weight;
    d.dse_exact_init = o.dse_exact_init;
    d.dse_fallback_rule = o.dse_fallback_rule;
    d.auto_dse_each_solve = o.auto_dse_each_solve;
    // A report only: the counters leave the path unchanged, the clock reads
    // add their own time to every solve.
    d.actual_work_counter = !o.work_csv.empty();
    d.actual_work_times = !o.work_csv.empty();
    for (const auto& assignment : o.dual_option_assignments) {
        // Checked when parsed, so this cannot fail.
        (void)setDualSimplexOption(d, assignment);
    }
    return d;
}

const char* statusName(Status s) {
    switch (s) {
        case Status::Optimal:
            return "optimal";
        case Status::Infeasible:
            return "infeasible";
        case Status::Unbounded:
            return "unbounded";
        default:
            return "error";
    }
}

std::unique_ptr<LpSolver> coldSolver(ArmKind kind, const Options& opt) {
    if (kind == ArmKind::DualCold) {
        auto d = std::make_unique<DualSimplexSolver>();
        d->setVerbose(false);
        d->setOptions(dualOptions(opt));
        return d;
    }
    if (kind == ArmKind::Barrier || kind == ArmKind::BarrierHsd) {
        auto b = std::make_unique<BarrierSolver>();
        BarrierOptions bo;
        bo.verbose = false;
        bo.algorithm = opt.barrier_algorithm;
        // The homogeneous self-dual model (#370) runs in the CPU IPM loop.
        bo.homogeneous = kind == ArmKind::BarrierHsd;
        b->setOptions(bo);
        return b;
    }
    auto p = std::make_unique<PdlpSolver>();
    PdlpOptions po;
    po.verbose = false;
    p->setOptions(po);
    return p;
}

const char* opName(lpseq::OpKind k) {
    using lpseq::OpKind;
    switch (k) {
        case OpKind::AddCols:
            return "add_cols";
        case OpKind::DelCols:
            return "del_cols";
        case OpKind::AddRows:
            return "add_rows";
        case OpKind::DelRows:
            return "del_rows";
        case OpKind::ColBounds:
            return "col_bounds";
        case OpKind::RowBounds:
            return "row_bounds";
        case OpKind::ColCosts:
            return "col_costs";
        case OpKind::Coeffs:
            return "coeffs";
        case OpKind::Solve:
            break;
    }
    return "solve";
}

// --edit-csv: the time of each warm solver's edit calls for one op (#442),
// outside the solve timer. after = the seq of the last solve ("-" before the
// first), items = the columns, rows or entries the op changes, basic = for
// del_cols the deleted columns that were basic (read before the call,
// untimed). With dual_infeas (#784), three more columns, untimed: repairs =
// the deletions a kept basis repairs (del_cols: the basic columns, del_rows:
// the rows whose logical was nonbasic, read before the call), then dual_inf
// and dual_inf_sum = the warm solver's measureDualInfeasibility() after the
// call, "-" where it has no basis or a coeffs op left it stale.
struct EditLog {
    std::ostream* out = nullptr;
    std::string after = "-";
    bool dual_infeas = false;
};

std::size_t opItems(const lpseq::Op& op) {
    using lpseq::OpKind;
    switch (op.kind) {
        case OpKind::AddCols:
        case OpKind::AddRows:
            return op.starts.size();
        case OpKind::DelCols:
        case OpKind::DelRows:
            return op.indices.size();
        default:
            return op.at.size();
    }
}

// Apply a change to the mirror and to every warm solver.
void apply(const lpseq::Op& op, LpProblem& lp, std::vector<Arm>& arms, EditLog& log) {
    using lpseq::OpKind;
    if (op.kind == OpKind::Solve) {
        return;
    }
    lpseq::applyToMirror(op, lp);
    for (auto& arm : arms) {
        if (!arm.warm) {
            continue;
        }
        DualSimplexSolver& s = *arm.warm;
        std::size_t basic = 0;
        std::size_t repairs = 0;
        if (log.out != nullptr && op.kind == OpKind::DelCols) {
            const auto basis = s.getBasis();
            for (const int j : op.indices) {
                if (static_cast<std::size_t>(j) < basis.size() && basis[j] == BasisStatus::Basic) {
                    ++basic;
                }
            }
            repairs = basic;
        } else if (log.dual_infeas && op.kind == OpKind::DelRows) {
            const auto basis = s.getBasis();
            const auto cols = static_cast<std::size_t>(lp.num_cols);
            for (const int i : op.indices) {
                const std::size_t k = cols + static_cast<std::size_t>(i);
                if (k < basis.size() && basis[k] != BasisStatus::Basic) {
                    ++repairs;
                }
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        switch (op.kind) {
            case OpKind::AddCols:
                s.addCols(op.starts, op.indices, op.values, op.cost, op.lower, op.upper);
                break;
            case OpKind::AddRows:
                s.addRows(op.starts, op.indices, op.values, op.lower, op.upper);
                break;
            case OpKind::DelCols:
                s.removeCols(op.indices);
                break;
            case OpKind::DelRows:
                s.removeRows(op.indices);
                break;
            case OpKind::ColBounds:
                for (std::size_t t = 0; t < op.at.size(); ++t) {
                    s.setColBounds(op.at[t], op.lower[t], op.upper[t]);
                }
                break;
            case OpKind::RowBounds:
                for (std::size_t t = 0; t < op.at.size(); ++t) {
                    s.setRowBounds(op.at[t], op.lower[t], op.upper[t]);
                }
                break;
            case OpKind::ColCosts:
                for (std::size_t t = 0; t < op.at.size(); ++t) {
                    s.setColObjective(op.at[t], op.cost[t]);
                }
                break;
            case OpKind::Coeffs:
                arm.stale = true;
                break;
            case OpKind::Solve:
                break;
        }
        // A coeffs op only marks the arm for a reload at the next solve,
        // which the solve row flags; it has no edit call to time.
        if (log.out != nullptr && op.kind != OpKind::Coeffs) {
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            *log.out << std::format("{},{},{},{},{},{:.9f}", log.after, arm.name, opName(op.kind),
                                    opItems(op), basic, secs);
            if (log.dual_infeas) {
                // A stale arm reloads (and rescales) at its next solve: its
                // model now is not the one that solve sees.
                const auto inf = arm.stale ? std::nullopt : s.measureDualInfeasibility();
                *log.out << std::format(",{}", repairs)
                         << (inf ? std::format(",{},{:.6e}", inf->count, inf->sum)
                                 : std::string(",-,-"));
            }
            *log.out << '\n';
        }
    }
}

int run(const Options& opt) {
    lpseq::checkManifest(opt.dir);
    LpProblem lp = lpseq::readMaster(opt.dir + "/master_0000.mps");

    std::vector<Arm> arms;
    for (const ArmKind k : opt.arms) {
        Arm a{k, "", nullptr};
        switch (k) {
            case ArmKind::DualWarm:
                a.name = "dual-warm";
                a.warm = std::make_unique<DualSimplexSolver>();
                a.warm->setVerbose(false);
                a.warm->setOptions(dualOptions(opt));
                a.warm->load(lp);
                break;
            case ArmKind::DualCold:
                a.name = "dual-cold";
                break;
            case ArmKind::Barrier:
                a.name = "barrier";
                break;
            case ArmKind::BarrierHsd:
                a.name = "barrier-hsd";
                break;
            case ArmKind::Pdlp:
                a.name = "pdlp";
                break;
        }
        arms.push_back(std::move(a));
    }

    // Every output file must be a file of its own, checked before any is
    // opened and again once all are, as a dangling symlink can start
    // resolving to a file just created.
    namespace fs = std::filesystem;
    const std::array<const std::string*, 6> outputs = {&opt.csv,          &opt.dual_stats_csv,
                                                       &opt.refactor_csv, &opt.edit_csv,
                                                       &opt.work_csv,     &opt.path_csv};
    const auto same_existing_file = [](const std::string& a, const std::string& b) {
        return !a.empty() && !b.empty() && fs::exists(a) && fs::exists(b) && fs::equivalent(a, b);
    };
    const auto same_file = [&](const std::string& a, const std::string& b) {
        return !a.empty() && !b.empty() &&
               (fs::weakly_canonical(fs::absolute(a)) == fs::weakly_canonical(fs::absolute(b)) ||
                same_existing_file(a, b));
    };
    const auto check_distinct = [&](const auto& same) {
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            for (std::size_t j = i + 1; j < outputs.size(); ++j) {
                if (same(*outputs[i], *outputs[j])) {
                    lpseq::fail(
                        "--csv, --dual-stats-csv, --refactor-csv, --edit-csv, --work-csv and "
                        "--path-csv must name different files");
                }
            }
        }
    };
    check_distinct(same_file);
    // Checked again after each open, so a clash stops the run before it
    // truncates a file outside the clash.
    const auto open = [&](std::ofstream& f, const std::string& path) {
        if (path.empty()) {
            return;
        }
        f.open(path);
        if (!f) {
            lpseq::fail(path + ": cannot write");
        }
        check_distinct(same_existing_file);
    };
    std::ofstream dual_stats;
    std::ofstream refactor_csv;
    std::ofstream edit_csv;
    std::ofstream work_csv;
    std::ofstream path_csv;
    std::ofstream csv_file;
    open(dual_stats, opt.dual_stats_csv);
    open(refactor_csv, opt.refactor_csv);
    open(edit_csv, opt.edit_csv);
    open(work_csv, opt.work_csv);
    open(path_csv, opt.path_csv);
    open(csv_file, opt.csv);

    std::ostream* out = csv_file.is_open() ? static_cast<std::ostream*>(&csv_file) : &std::cout;
    *out << lpseq::kCsvHeader;
    if (dual_stats.is_open()) {
        dual_stats << "seq,arm,added_columns,dual_pivots,primal_pivots,primal_degenerate_pivots,"
                      "primal_bound_perturbation_activations,box_phase1_iterations\n";
    }
    if (refactor_csv.is_open()) {
        refactor_csv << kRefactorCsvHeader;
    }
    if (work_csv.is_open()) {
        writeWorkHeader(work_csv);
    }
    if (path_csv.is_open()) {
        path_csv << kPathCsvHeader;
    }

    EditLog log;
    if (edit_csv.is_open()) {
        edit_csv << "after,arm,op,items,basic,seconds"
                 << (opt.edit_dual_infeas ? ",repairs,dual_inf,dual_inf_sum\n" : "\n");
        log.out = &edit_csv;
        log.dual_infeas = opt.edit_dual_infeas;
    }

    std::ifstream ops(opt.dir + "/ops.txt");
    if (!ops) {
        lpseq::fail(opt.dir + "/ops.txt: cannot open");
    }
    bool all_match = true;
    std::size_t added_columns = 0;
    lpseq::Op op;
    while (lpseq::readOp(ops, lp.num_rows, lp.num_cols, op)) {
        if (op.kind != lpseq::OpKind::Solve) {
            apply(op, lp, arms, log);
            if (op.kind == lpseq::OpKind::AddCols) {
                added_columns += op.starts.size();
            }
            continue;
        }
        for (Arm& arm : arms) {
            std::unique_ptr<LpSolver> cold;
            LpSolver* s = arm.warm.get();
            bool reloaded = false;
            if (arm.warm && arm.stale) {
                // The dimensions are the same, so the basis carries over
                // (none before the first solve).
                const auto basis = arm.warm->getBasis();
                arm.warm->load(lp);
                arm.warm->setBasis(basis);
                arm.stale = false;
                reloaded = true;
            }
            if (s == nullptr) {
                cold = coldSolver(arm.kind, opt);
                cold->load(lp);
                s = cold.get();
            }
            const auto t0 = std::chrono::steady_clock::now();
            const LpResult r = s->solve();
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            // PDLP is a first-order method: it stops at its own, looser
            // relative gap, so it is held to --pdlp-rel-tol.
            const Real tol = arm.kind == ArmKind::Pdlp ? opt.pdlp_rel_tol : opt.rel_tol;
            Real err = 0.0;
            all_match =
                lpseq::matches(op, statusName(r.status), r.objective, tol, err) && all_match;
            lpseq::writeRow(*out, op, arm.name, statusName(r.status), r.objective, err,
                            r.iterations, secs, reloaded);
            if (dual_stats.is_open()) {
                if (const auto* dual = dynamic_cast<const DualSimplexSolver*>(s)) {
                    const auto& stats = dual->getDegeneracyStats();
                    dual_stats << op.seq << ',' << arm.name << ',' << added_columns << ','
                               << stats.dual_pivots << ',' << stats.primal_pivots << ','
                               << stats.primal_degenerate_pivots << ','
                               << stats.primal_bound_perturbation_activations << ','
                               << stats.box_phase1_iterations << '\n';
                }
            }
            if (refactor_csv.is_open()) {
                if (const auto* dual = dynamic_cast<const DualSimplexSolver*>(s)) {
                    writeRefactorRow(refactor_csv, op.seq, arm.name, r.iterations, *dual);
                }
            }
            if (work_csv.is_open()) {
                if (const auto* dual = dynamic_cast<const DualSimplexSolver*>(s)) {
                    writeWorkRow(work_csv, op.seq, arm.name, r.iterations, *dual);
                }
            }
            if (path_csv.is_open()) {
                if (const auto* dual = dynamic_cast<const DualSimplexSolver*>(s)) {
                    // A cold arm's solver is new to each solve.
                    arm.devex_next =
                        writePathRow(path_csv, op.seq, arm.name, r.iterations, added_columns,
                                     dualOptions(opt).pricing == PricingStrategy::Devex,
                                     arm.warm != nullptr && arm.devex_next, *dual);
                }
            }
        }
        added_columns = 0;
        log.after = op.seq;
    }
    if (edit_csv.is_open()) {
        edit_csv.close();
        if (!edit_csv) {
            lpseq::fail(opt.edit_csv + ": write failed");
        }
    }
    if (dual_stats.is_open()) {
        dual_stats.close();
        if (!dual_stats) {
            lpseq::fail(opt.dual_stats_csv + ": write failed");
        }
    }
    if (refactor_csv.is_open()) {
        refactor_csv.close();
        if (!refactor_csv) {
            lpseq::fail(opt.refactor_csv + ": write failed");
        }
    }
    if (work_csv.is_open()) {
        work_csv.close();
        if (!work_csv) {
            lpseq::fail(opt.work_csv + ": write failed");
        }
    }
    if (path_csv.is_open()) {
        path_csv.close();
        if (!path_csv) {
            lpseq::fail(opt.path_csv + ": write failed");
        }
    }
    return all_match ? 0 : 1;
}

void usage() {
    std::cerr
        << "usage: mipx-lpseq-replay DIR [--arm dual-warm|dual-cold|barrier|barrier-hsd|pdlp]... "
           "[--barrier-ne dense|sparse] [--primal-devex|--no-primal-devex] "
           "[--primal-bound-perturbation] "
           "[--dual-keep-basis-on-row-removal|--no-dual-keep-basis-on-row-removal] [--rel-tol T] "
           "[--pdlp-rel-tol T] [--csv FILE] "
           "[--dual-stats-csv FILE] "
           "[--refactor-csv FILE] [--edit-csv FILE] [--edit-dual-infeas] [--work-csv FILE] "
           "[--path-csv FILE] [--pricing auto|dse|devex] [--warm-box-phase1|--no-warm-box-phase1] "
           "[--warm-exact-dse-init|--no-warm-exact-dse-init] "
           "[--dse-retain-weights|--no-dse-retain-weights] "
           "[--dse-exact-pivot-weight|--no-dse-exact-pivot-weight] [--dse-exact-init] "
           "[--dse-fallback cost|highs] [--auto-dse-each-solve|--no-auto-dse-each-solve] "
           "[--dual-option NAME=VALUE]...\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--arm" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "dual-warm") {
                opt.arms.push_back(ArmKind::DualWarm);
            } else if (v == "dual-cold") {
                opt.arms.push_back(ArmKind::DualCold);
            } else if (v == "barrier") {
                opt.arms.push_back(ArmKind::Barrier);
            } else if (v == "barrier-hsd") {
                opt.arms.push_back(ArmKind::BarrierHsd);
            } else if (v == "pdlp") {
                opt.arms.push_back(ArmKind::Pdlp);
            } else {
                usage();
                return 2;
            }
        } else if (a == "--barrier-ne" && i + 1 < argc) {
            // CPU normal-equations factor, as mipx-solve --barrier-ne X --no-gpu.
            const std::string v = argv[++i];
            if (v == "dense") {
                opt.barrier_algorithm = BarrierAlgorithm::CpuCholesky;
            } else if (v == "sparse") {
                opt.barrier_algorithm = BarrierAlgorithm::CpuSparseCholesky;
            } else {
                usage();
                return 2;
            }
        } else if (a == "--primal-devex") {
            opt.primal_devex = true;
        } else if (a == "--no-primal-devex") {
            opt.primal_devex = false;
        } else if (a == "--primal-bound-perturbation") {
            opt.primal_bound_perturbation = true;
        } else if (a == "--warm-box-phase1") {
            opt.warm_box_phase1 = true;
        } else if (a == "--no-warm-box-phase1") {
            opt.warm_box_phase1 = false;
        } else if (a == "--warm-exact-dse-init") {
            opt.warm_exact_dse_init = true;
        } else if (a == "--no-warm-exact-dse-init") {
            opt.warm_exact_dse_init = false;
        } else if (a == "--dse-retain-weights") {
            opt.dse_retain_weights = true;
        } else if (a == "--no-dse-retain-weights") {
            opt.dse_retain_weights = false;
        } else if (a == "--dse-exact-pivot-weight") {
            opt.dse_exact_pivot_weight = true;
        } else if (a == "--no-dse-exact-pivot-weight") {
            opt.dse_exact_pivot_weight = false;
        } else if (a == "--dse-exact-init") {
            opt.dse_exact_init = true;
        } else if (a == "--auto-dse-each-solve") {
            opt.auto_dse_each_solve = true;
        } else if (a == "--no-auto-dse-each-solve") {
            opt.auto_dse_each_solve = false;
        } else if (a == "--dse-fallback" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "cost") {
                opt.dse_fallback_rule = DseFallbackRule::Cost;
            } else if (v == "highs") {
                opt.dse_fallback_rule = DseFallbackRule::HiGHS;
            } else {
                usage();
                return 2;
            }
        } else if (a == "--dual-keep-basis-on-row-removal") {
            opt.keep_basis_on_row_removal = true;
        } else if (a == "--no-dual-keep-basis-on-row-removal") {
            opt.keep_basis_on_row_removal = false;
        } else if (a == "--dual-option" && i + 1 < argc) {
            const std::string v = argv[++i];
            DualSimplexOptions check;
            if (auto set = setDualSimplexOption(check, v); !set) {
                std::cerr << set.error() << "\n";
                usage();
                return 2;
            }
            opt.dual_option_assignments.push_back(v);
        } else if (a == "--rel-tol" && i + 1 < argc) {
            opt.rel_tol = std::atof(argv[++i]);
        } else if (a == "--pdlp-rel-tol" && i + 1 < argc) {
            opt.pdlp_rel_tol = std::atof(argv[++i]);
        } else if (a == "--csv" && i + 1 < argc) {
            opt.csv = argv[++i];
        } else if (a == "--dual-stats-csv" && i + 1 < argc) {
            opt.dual_stats_csv = argv[++i];
        } else if (a == "--refactor-csv" && i + 1 < argc) {
            opt.refactor_csv = argv[++i];
        } else if (a == "--edit-csv" && i + 1 < argc) {
            opt.edit_csv = argv[++i];
        } else if (a == "--edit-dual-infeas") {
            opt.edit_dual_infeas = true;
        } else if (a == "--work-csv" && i + 1 < argc) {
            opt.work_csv = argv[++i];
        } else if (a == "--path-csv" && i + 1 < argc) {
            opt.path_csv = argv[++i];
        } else if (a == "--pricing" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "auto") {
                opt.pricing = PricingStrategy::Auto;
            } else if (v == "dse") {
                opt.pricing = PricingStrategy::SteepestEdge;
            } else if (v == "devex") {
                opt.pricing = PricingStrategy::Devex;
            } else {
                usage();
                return 2;
            }
        } else if (!a.empty() && a[0] != '-' && opt.dir.empty()) {
            opt.dir = a;
        } else {
            usage();
            return 2;
        }
    }
    if (opt.dir.empty() || (opt.edit_dual_infeas && opt.edit_csv.empty())) {
        usage();
        return 2;
    }
    if (opt.arms.empty()) {
        opt.arms.push_back(ArmKind::DualWarm);
    }
    try {
        return run(opt);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
}
