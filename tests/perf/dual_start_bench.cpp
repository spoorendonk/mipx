// mipx-dual-start-bench (#618, step 1): do approximate duals help the dual
// simplex as a start? It takes duals of known quality, the optimal ones with
// relative noise, builds a start basis from their reduced costs and counts
// the dual simplex's iterations from it against a cold solve.
//
// Per LP: presolve (PresolveOptions' defaults, unless --no-presolve), then on
// the reduced LP a cold DualSimplexSolver solve with its defaults, which gives
// the optimal duals y*. For each noise level sigma and seed,
//   y~_i = y*_i + sigma * xi_i * max(|y*_i|, ybar),  xi_i ~ N(0, 1),
// with ybar the mean |y*_i| over the nonzero ones (1 if none), so rows with a
// zero dual get noise too. From d~ = c - A^T y~ (minimization form), the
// start basis:
//   - a column is a candidate to be basic when |d~_j| <= tau_j, else it sits
//     at the bound its sign says (lower for d~_j > 0) when that bound is
//     finite, and is a candidate otherwise; a fixed column is Fixed;
//   - a row's logical is a candidate when |y~_i| <= tau_i, else it sits at
//     the side its sign says (row_lower for y~_i > 0) when that side is
//     finite, and is a candidate otherwise; an equality row's is Fixed;
//   - the candidates go through the rank-revealing LU, as the barrier's
//     crossover start does: those it pivots on are basic, the rest go to
//     their bound by sign, and the logical of each row left without a pivot
//     is basic.
// tau is k (--k, default 3) times the noise the reduced cost would carry,
// estimated from y~ and sigma (so the source is assumed to know its error,
// which is kinder than a real one), plus a floor of 1e-9 relative to the
// terms of d~_j:
//   tau_j = k * sigma * sqrt(sum_i a_ij^2 * max(|y~_i|, ybar)^2)
//           + 1e-9 * (1 + |c_j| + sum_i |a_ij y~_i|),
//   tau_i = k * sigma * max(|y~_i|, ybar) + 1e-9 * (1 + |y~_i|).
// Then a fresh solver with the same defaults loads the reduced LP, takes the
// basis (setBasis) and solves. Arms: "cold", "optimal_basis" (the cold
// solve's own basis, a check of the warm path) and "sigma=<s>" per level and
// seed (--seeds draws, 0 to N-1; sigma = 0 has one, as it draws nothing).
// Draw `seed` of the level at position p of --sigmas seeds the generator
// (std::mt19937_64) with 618 + 1000 p + seed, so a row reproduces with the
// same --sigmas list, not with another list holding the same level. A start
// only changes the path, so every arm must reach the cold solve's status and
// objective; the row's obj_rel_diff says how close. The solver may re-solve
// a warm start cold when its answer fails the unscaled check; those
// iterations count against the start.
//
// One CSV row per arm on stdout (with --csv, appended there too):
//   instance,arm,sigma,seed,status,objective,obj_rel_diff,iterations,
//   work_units,seconds,candidates,basic_structurals,basis_overlap,
//   dual_rel_err,rows,cols,nnz
// basis_overlap is the share of the start's basic variables that are basic
// at the cold optimum; dual_rel_err is ||y~ - y*||_2 / max(1, ||y*||_2).
// A warm arm's time limit is --warm-time-factor (default 4) times the cold
// solve's seconds, at least 2 s and at most --time-limit: a start that takes
// that long has not helped.
//
// --warm-verdict-as-cold sets DualSimplexOptions::warm_verdict_as_cold in
// every arm (#645): a warm verdict then gets the cold one's unscaled clean-up
// and no more, instead of the check that solves a refuted one again cold.
//
// --write-starts DIR writes each sigma arm's start basis, of the presolved LP
// as setBasis takes it, to DIR/<instance>_sigma<s>_seed<k>.bas (#634): a
// first line "<cols> <rows>", then one letter per variable, columns then row
// logicals, 100 to a line: B basic, L at lower, U at upper, X fixed, F free.
// A regression test reads one back with the same presolve to hold a start.

#include "lp/rank_revealing_lu.h"
#include "mipx/deadline.h"
#include "mipx/dual_simplex.h"
#include "mipx/presolve.h"
#include "presolve_bench_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace mipx;
namespace pb = mipx::presolve_bench;

constexpr const char* kUsage =
    "Usage: mipx-dual-start-bench MODEL [--name NAME] [--format auto|mps|lp]\n"
    "         [--csv FILE] [--no-presolve] [--sigmas S1,S2,...] [--seeds N]\n"
    "         [--k K] [--time-limit SECONDS] [--warm-time-factor F]\n"
    "         [--write-starts DIR] [--warm-verdict-as-cold]\n";

struct Options {
    pb::CommonOptions common;
    bool presolve = true;
    std::vector<double> sigmas{0.0, 1e-4, 1e-3, 1e-2, 1e-1};
    int seeds = 3;
    double k = 3.0;
    double time_limit = 60.0;
    double warm_time_factor = 4.0;
    std::string write_starts;
    bool warm_verdict_as_cold = false;
};

std::vector<double> parseList(const std::string& text) {
    std::vector<double> out;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        char* end = nullptr;
        const double v = std::strtod(item.c_str(), &end);
        if (item.empty() || end != item.c_str() + item.size() || !(v >= 0.0)) {
            pb::usageError(kUsage, "--sigmas takes non-negative numbers separated by commas");
        }
        out.push_back(v);
    }
    return out;
}

double parsePositive(const std::string& flag, const std::string& text) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !(v > 0.0)) {
        pb::usageError(kUsage, flag + " takes a positive number");
    }
    return v;
}

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        if (pb::parseCommon(argc, argv, i, opt.common, kUsage)) {
            continue;
        }
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                pb::usageError(kUsage, arg + " needs a value");
            }
            return argv[++i];
        };
        if (arg == "--no-presolve") {
            opt.presolve = false;
        } else if (arg == "--sigmas") {
            opt.sigmas = parseList(value());
        } else if (arg == "--seeds") {
            const std::string text = value();
            char* end = nullptr;
            const long v = std::strtol(text.c_str(), &end, 10);
            if (text.empty() || end != text.c_str() + text.size() || v < 1 || v > 1000) {
                pb::usageError(kUsage, "--seeds takes a whole number from 1 to 1000");
            }
            opt.seeds = static_cast<int>(v);
        } else if (arg == "--k") {
            opt.k = parsePositive(arg, value());
        } else if (arg == "--time-limit") {
            opt.time_limit = parsePositive(arg, value());
        } else if (arg == "--warm-time-factor") {
            opt.warm_time_factor = parsePositive(arg, value());
        } else if (arg == "--write-starts") {
            opt.write_starts = value();
        } else if (arg == "--warm-verdict-as-cold") {
            opt.warm_verdict_as_cold = true;
        } else {
            pb::usageError(kUsage, "unknown argument " + arg);
        }
    }
    if (opt.common.path.empty()) {
        pb::usageError(kUsage, "no model file");
    }
    if (opt.common.repeats != 1) {
        pb::usageError(kUsage, "--repeats is not supported: iterations are the measure");
    }
    return opt;
}

const char* statusName(Status s) {
    switch (s) {
        case Status::Optimal:
            return "optimal";
        case Status::Infeasible:
            return "infeasible";
        case Status::Unbounded:
            return "unbounded";
        case Status::TimeLimit:
            return "time_limit";
        case Status::IterLimit:
            return "iter_limit";
        default:
            return "other";
    }
}

struct Run {
    LpResult result;
    double seconds = 0.0;
    std::vector<Real> duals;
    std::vector<BasisStatus> basis;
};

Run solve(const LpProblem& lp, double time_limit, const std::vector<BasisStatus>* start,
          bool warm_verdict_as_cold) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions dopts = solver.getOptions();
    dopts.max_solve_seconds = time_limit;
    dopts.warm_verdict_as_cold = warm_verdict_as_cold;
    solver.setOptions(dopts);
    solver.load(lp);
    if (start != nullptr) {
        solver.setBasis(*start);
    }
    Run run;
    run.seconds = pb::secondsOf([&] { run.result = solver.solve(); });
    if (run.result.status == Status::Optimal) {
        run.duals = solver.getDualValues();
        run.basis = solver.getBasis();
    }
    return run;
}

struct Start {
    std::vector<BasisStatus> basis;
    Index candidates = 0;
};

/// The bound a nonbasic variable with minimization-form reduced cost `d`
/// sits at, given its bounds: the one the sign says when finite, else the
/// other finite one, else Free.
BasisStatus boundBySign(Real d, Real lower, Real upper) {
    if (lower == upper) {
        return BasisStatus::Fixed;
    }
    const bool has_lower = std::isfinite(lower);
    const bool has_upper = std::isfinite(upper);
    if (d >= 0.0) {
        return has_lower ? BasisStatus::AtLower
                         : (has_upper ? BasisStatus::AtUpper : BasisStatus::Free);
    }
    return has_upper ? BasisStatus::AtUpper
                     : (has_lower ? BasisStatus::AtLower : BasisStatus::Free);
}

/// The start basis from approximate duals `y` (minimization form), as the
/// file's header describes it.
Start startFromDuals(const LpProblem& lp, std::span<const Real> c, std::span<const Real> y,
                     double sigma, double ybar, double k) {
    const Index n = lp.num_cols;
    const Index m = lp.num_rows;
    std::vector<Real> aty(static_cast<std::size_t>(n), 0.0);
    lp.matrix.multiplyTranspose(y, aty);
    std::vector<Real> d(static_cast<std::size_t>(n));
    for (Index j = 0; j < n; ++j) {
        d[j] = c[j] - aty[j];
    }

    Start start;
    start.basis.resize(static_cast<std::size_t>(n + m));
    std::vector<Index> starts{0}, rows, vars;
    std::vector<Real> values;
    const auto finishColumn = [&](Index var) {
        vars.push_back(var);
        starts.push_back(static_cast<Index>(rows.size()));
    };
    for (Index i = 0; i < m; ++i) {
        const Real lo = lp.row_lower[i];
        const Real up = lp.row_upper[i];
        if (lo == up) {
            start.basis[n + i] = BasisStatus::Fixed;
            continue;
        }
        const Real tau =
            k * sigma * std::max<Real>(std::abs(y[i]), ybar) + 1e-9 * (1.0 + std::abs(y[i]));
        const BasisStatus side = boundBySign(y[i], lo, up);
        start.basis[n + i] = side;
        const bool sign_side_finite = y[i] >= 0.0 ? std::isfinite(lo) : std::isfinite(up);
        if (std::abs(y[i]) <= tau || !sign_side_finite) {
            rows.push_back(i);
            values.push_back(1.0);
            finishColumn(n + i);
        }
    }
    for (Index j = 0; j < n; ++j) {
        const Real lo = lp.col_lower[j];
        const Real up = lp.col_upper[j];
        const BasisStatus side = boundBySign(d[j], lo, up);
        start.basis[j] = side;
        if (side == BasisStatus::Fixed) {
            continue;
        }
        const auto col = lp.matrix.col(j);
        Real noise2 = 0.0;
        Real terms = 0.0;
        for (Index e = 0; e < col.size(); ++e) {
            const Real yi = y[col.indices[e]];
            const Real s = std::max<Real>(std::abs(yi), ybar);
            noise2 += col.values[e] * col.values[e] * s * s;
            terms += std::abs(col.values[e] * yi);
        }
        const Real tau = k * sigma * std::sqrt(noise2) + 1e-9 * (1.0 + std::abs(c[j]) + terms);
        const bool sign_side_finite = d[j] >= 0.0 ? std::isfinite(lo) : std::isfinite(up);
        if (std::abs(d[j]) > tau && sign_side_finite) {
            continue;
        }
        // Raw CSR can repeat an entry; the CSC view groups a row's entries,
        // so sum them as the simplex does (as crossoverBasis does).
        for (Index e = 0; e < col.size();) {
            const Index row = col.indices[e];
            Real value = 0.0;
            do {
                value += col.values[e++];
            } while (e < col.size() && col.indices[e] == row);
            if (value != 0.0) {
                rows.push_back(row);
                values.push_back(value);
            }
        }
        finishColumn(j);
    }
    start.candidates = static_cast<Index>(vars.size());

    RankRevealingLU rank;
    rank.setup(m, starts, rows, values);
    (void)rank.build();
    const auto rejected = rank.colWithNoPivot();
    auto next_rejected = rejected.begin();
    for (Index v = 0; v < static_cast<Index>(vars.size()); ++v) {
        if (next_rejected != rejected.end() && *next_rejected == v) {
            ++next_rejected;
        } else {
            start.basis[vars[v]] = BasisStatus::Basic;
        }
    }
    for (Index i : rank.rowWithNoPivot()) {
        if (i < m) {
            start.basis[n + i] = BasisStatus::Basic;
        }
    }
    // setBasis ignores a basis without m basics, which would turn the arm
    // into a cold solve without saying so.
    const auto basics = std::count(start.basis.begin(), start.basis.end(), BasisStatus::Basic);
    if (basics != m) {
        std::fprintf(stderr, "Error: the start has %td basics, not %d\n", basics, m);
        std::exit(pb::kExitCheckFailed);
    }
    return start;
}

/// Writes `basis` in the file format the header describes.
void writeStart(const std::string& path, const std::vector<BasisStatus>& basis, Index n, Index m) {
    std::ofstream out(path);
    if (!out) {
        std::fprintf(stderr, "Error: cannot write %s\n", path.c_str());
        std::exit(pb::kExitUsage);
    }
    out << n << ' ' << m << '\n';
    constexpr std::size_t kPerLine = 100;
    for (std::size_t v = 0; v < basis.size(); ++v) {
        char letter = 'B';
        switch (basis[v]) {
            case BasisStatus::Basic:
                letter = 'B';
                break;
            case BasisStatus::AtLower:
                letter = 'L';
                break;
            case BasisStatus::AtUpper:
                letter = 'U';
                break;
            case BasisStatus::Fixed:
                letter = 'X';
                break;
            case BasisStatus::Free:
                letter = 'F';
                break;
        }
        out << letter;
        if ((v + 1) % kPerLine == 0 || v + 1 == basis.size()) {
            out << '\n';
        }
    }
    if (!out) {
        std::fprintf(stderr, "Error: cannot write %s\n", path.c_str());
        std::exit(pb::kExitUsage);
    }
}

struct Out {
    std::string instance;
    const LpProblem* lp = nullptr;
    Real cold_objective = 0.0;
    std::vector<std::string> lines;

    void add(const std::string& arm, double sigma, int seed, const Run& run, Index candidates,
             Index basic_structurals, double overlap, double dual_err) {
        char buf[512];
        const Real obj = run.result.objective;
        const double rel =
            std::abs(obj - cold_objective) / std::max<Real>(1.0, std::abs(cold_objective));
        std::snprintf(buf, sizeof(buf),
                      "%s,%s,%.3g,%d,%s,%.12g,%.3g,%d,%.6g,%.6g,%d,%d,%.4g,%.4g,%d,%d,%d",
                      instance.c_str(), arm.c_str(), sigma, seed, statusName(run.result.status),
                      obj, rel, run.result.iterations, run.result.work_units, run.seconds,
                      candidates, basic_structurals, overlap, dual_err, lp->num_rows, lp->num_cols,
                      lp->matrix.numNonzeros());
        lines.emplace_back(buf);
        std::printf("%s\n", buf);
        std::fflush(stdout);
    }
};

constexpr const char* kHeader =
    "instance,arm,sigma,seed,status,objective,obj_rel_diff,iterations,work_units,seconds,"
    "candidates,basic_structurals,basis_overlap,dual_rel_err,rows,cols,nnz";

void appendCsv(const std::string& csv, const std::vector<std::string>& lines) {
    if (csv.empty()) {
        return;
    }
    bool fresh = true;
    {
        std::ifstream in(csv);
        std::string first;
        if (in && std::getline(in, first)) {
            fresh = false;
            if (first != kHeader) {
                std::fprintf(stderr, "Error: %s has other columns than this run's\n", csv.c_str());
                std::exit(pb::kExitUsage);
            }
        }
    }
    std::ofstream out(csv, std::ios::app);
    if (!out) {
        std::fprintf(stderr, "Error: cannot write %s\n", csv.c_str());
        std::exit(pb::kExitUsage);
    }
    if (fresh) {
        out << kHeader << '\n';
    }
    for (const auto& line : lines) {
        out << line << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const std::string instance =
        opt.common.name.empty() ? pb::instanceName(opt.common.path) : opt.common.name;
    const LpProblem original = pb::readOrExit(opt.common);

    LpProblem lp;
    if (opt.presolve) {
        Presolver presolver;
        lp = presolver.presolve(original);
        if (presolver.isInfeasible() || lp.num_rows == 0 || lp.num_cols == 0) {
            std::fprintf(stderr, "%s: presolve settled it, nothing to measure\n", instance.c_str());
            return pb::kExitOk;
        }
    } else {
        lp = original;
    }

    std::printf("%s\n", kHeader);
    Out out;
    out.instance = instance;
    out.lp = &lp;

    const Run cold = solve(lp, opt.time_limit, nullptr, opt.warm_verdict_as_cold);
    out.cold_objective = cold.result.objective;
    out.add("cold", 0.0, 0, cold, 0, 0, 0.0, 0.0);
    if (cold.result.status != Status::Optimal) {
        appendCsv(opt.common.csv, out.lines);
        return pb::kExitOk;
    }

    const Index n = lp.num_cols;
    const Index m = lp.num_rows;
    const auto isBasicAtOptimum = [&](Index v) { return cold.basis[v] == BasisStatus::Basic; };
    const auto basisStats = [&](const std::vector<BasisStatus>& basis, Index& structurals) {
        Index basic = 0;
        Index shared = 0;
        structurals = 0;
        for (Index v = 0; v < n + m; ++v) {
            if (basis[v] == BasisStatus::Basic) {
                ++basic;
                shared += isBasicAtOptimum(v) ? 1 : 0;
                structurals += v < n ? 1 : 0;
            }
        }
        return basic > 0 ? static_cast<double>(shared) / basic : 0.0;
    };
    const double warm_limit =
        std::min(opt.time_limit, std::max(2.0, opt.warm_time_factor * cold.seconds));

    {
        const Run warm = solve(lp, warm_limit, &cold.basis, opt.warm_verdict_as_cold);
        Index structurals = 0;
        const double overlap = basisStats(cold.basis, structurals);
        out.add("optimal_basis", 0.0, 0, warm, 0, structurals, overlap, 0.0);
    }

    // Minimization form: the solver reports duals and reduced costs in the
    // model's sense, so negate both for a maximization.
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    std::vector<Real> c(lp.obj);
    std::vector<Real> ystar(cold.duals);
    for (auto& v : c) {
        v *= sense;
    }
    for (auto& v : ystar) {
        v *= sense;
    }
    double ybar = 0.0;
    double ynorm2 = 0.0;
    Index nonzero = 0;
    for (const Real v : ystar) {
        if (v != 0.0) {
            ybar += std::abs(v);
            ++nonzero;
        }
        ynorm2 += v * v;
    }
    ybar = nonzero > 0 ? ybar / nonzero : 1.0;

    for (std::size_t s = 0; s < opt.sigmas.size(); ++s) {
        const double sigma = opt.sigmas[s];
        const int seeds = sigma == 0.0 ? 1 : opt.seeds;
        for (int seed = 0; seed < seeds; ++seed) {
            std::mt19937_64 rng(618u + 1000u * static_cast<unsigned>(s) +
                                static_cast<unsigned>(seed));
            std::normal_distribution<double> normal(0.0, 1.0);
            std::vector<Real> y(ystar);
            double err2 = 0.0;
            if (sigma > 0.0) {
                for (auto& v : y) {
                    const double delta = sigma * normal(rng) * std::max<double>(std::abs(v), ybar);
                    v += delta;
                    err2 += delta * delta;
                }
            }
            const Start start = startFromDuals(lp, c, y, sigma, ybar, opt.k);
            if (!opt.write_starts.empty()) {
                char file[96];
                std::snprintf(file, sizeof(file), "_sigma%g_seed%d.bas", sigma, seed);
                writeStart(opt.write_starts + "/" + instance + file, start.basis, n, m);
            }
            const Run warm = solve(lp, warm_limit, &start.basis, opt.warm_verdict_as_cold);
            Index structurals = 0;
            const double overlap = basisStats(start.basis, structurals);
            char arm[32];
            std::snprintf(arm, sizeof(arm), "sigma=%g", sigma);
            out.add(arm, sigma, seed, warm, start.candidates, structurals, overlap,
                    std::sqrt(err2) / std::max(1.0, std::sqrt(ynorm2)));
        }
    }
    appendCsv(opt.common.csv, out.lines);
    return pb::kExitOk;
}
