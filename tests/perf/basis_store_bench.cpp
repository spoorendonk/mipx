// mipx-basis-store-bench (#648, part 4 of #639): does BasisStore pay on
// families of same-structure LPs, what guard share keeps its losses small,
// which pick rule is better, and what does an LP of a new structure pay?
//
// Every solve here is the LP relaxation of the model as given (integer
// columns read as continuous). Two arms:
//   cold  : the pipeline BasisStore runs for a member without a stored basis,
//           without the store: PresolveOptions::dualSimplex() (the model as given
//           when presolve is infeasible or removes nothing), the dual simplex with
//           its defaults on the LP that leaves, postsolve, and the CLI's check
//           on the model as given, which solves the model again without
//           presolve when presolve added a miss of more than 1e-6.
//   store : BasisStore::solve(), under --capacity and one (guard share, pick)
//           of --shares x --picks.
// Both timed regions are the whole call, presolve, completion and check
// included; wall (steady_clock) and user-space instructions (perf_event_open;
// -1 when the kernel refuses it) cover the same region.
//
// Family mode (MODEL): member k of a family of the model is
//   c_j (1 + eps xi) for each c_j != 0,
//   the finite sides of inequality rows relaxed outward by
//     eps |xi| max(|side|, 1),
//   the finite bounds of columns that are not fixed relaxed outward alike,
// with xi ~ N(0, 1) drawn in that order (columns, rows, columns) from
// std::mt19937_64 seeded 648000 + k. Relaxing keeps every member feasible and
// keeps the structure key (equality rows and fixed columns do not move);
// costs move both ways. For each --eps, one store per (share, pick) solves
// members 0 to --train - 1 in order (block "train", one rep), then each
// held-out member, --train to --train + --held-out - 1, is solved cold and by
// a copy of each trained store, so held-out members do not see each other and
// every rep starts from the same store (block "heldout"). Block "newkey": the
// model itself, through a fresh store (its key is new) against cold, under
// the first share and pick: the store's own overhead on a new structure.
//
// Sequence mode (--lpseq DIR, lpseq_format.h): the LP at each solve of the
// sequence is a member; a store under the first share and pick solves them
// in order once, and each member is then solved cold and by a copy of the
// store as it stood before that member (block "seq"). A column-generation
// sequence changes its structure at most solves, so it measures mostly the
// overhead of a new key.
//
// Reps are paired and interleaved: for member k and rep r, the arms run in
// the order cold, store configs when k + r is even, and reversed when odd.
// Every store solve, train members' included (each train member is also
// solved cold once, untimed for the summary), must reach the cold arm's
// status and, when optimal, its objective within 1e-6 of max(1, |cold|); a
// cold solve must end proven (optimal, infeasible or unbounded). A solve that
// does not is check=fail, and the bench exits 1. Both arms already apply the
// CLI's check on the model as given, which accepts a postsolved point whose
// miss stays within the reduced point's own plus 1e-6, so the largest miss on
// the model as given is reported (column violation) and not checked here.
//
// One CSV row per solve on stdout (with --csv, appended there too); the
// header is kHeader. Column work is the arm's work count W, every solve of
// the call added up (DualSimplexSolver::solveWork(), #651); warm_work and
// work_cap are the store's warm solve's W and the guard's work cap on it;
// fired says which cap of the guard fired: none, iter or work, or skip when
// the family's warm setup work alone reached the work cap and the member was
// solved cold without a warm attempt; warm_setup_work is the warm solve's
// setup work, which that rule averages (#866). A summary on
// stderr gives, per block, eps and config, the geometric mean over members
// of median store / median cold over reps, in wall, in instructions and in
// W, and the largest member's wall ratio.

#include "lpseq_format.h"
#include "lpseq_mirror.h"
#include "mipx/basis_store.h"
#include "mipx/dual_simplex.h"
#include "mipx/presolve.h"
#include "presolve_bench_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <linux/perf_event.h>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {

using namespace mipx;
namespace pb = mipx::presolve_bench;

constexpr const char* kUsage =
    "Usage: mipx-basis-store-bench MODEL | --lpseq DIR [--name NAME] [--format auto|mps|lp]\n"
    "         [--csv FILE] [--eps E1,E2,...] [--train T] [--held-out H] [--reps R]\n"
    "         [--shares S1,S2,...] [--picks latest,nearest] [--capacity K]\n"
    "         [--time-limit SECONDS]\n";

struct Options {
    pb::CommonOptions common;
    std::string lpseq;
    std::vector<double> eps{0.01, 0.1};
    int train = 5;
    int held_out = 3;
    int reps = 3;
    std::vector<double> shares{0.1, 0.2, 0.3};
    std::vector<BasisStoreOptions::Pick> picks{BasisStoreOptions::Pick::Latest,
                                               BasisStoreOptions::Pick::Nearest};
    Index capacity = 4;
    double time_limit = 60.0;
};

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        out.push_back(item);
    }
    return out;
}

double parseNumber(const std::string& flag, const std::string& text, bool positive) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !(positive ? v > 0.0 : v >= 0.0) ||
        !std::isfinite(v)) {
        pb::usageError(kUsage,
                       flag + (positive ? " takes positive numbers" : " takes numbers >= 0"));
    }
    return v;
}

int parseCount(const std::string& flag, const std::string& text, int low) {
    char* end = nullptr;
    const long v = std::strtol(text.c_str(), &end, 10);
    if (text.empty() || end != text.c_str() + text.size() || v < low || v > 1000) {
        pb::usageError(kUsage,
                       flag + " takes a whole number from " + std::to_string(low) + " to 1000");
    }
    return static_cast<int>(v);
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
        if (arg == "--lpseq") {
            opt.lpseq = value();
        } else if (arg == "--eps" || arg == "--shares") {
            std::vector<double> list;
            for (const auto& item : split(value())) {
                list.push_back(parseNumber(arg, item, arg == "--eps"));
            }
            (arg == "--eps" ? opt.eps : opt.shares) = list;
        } else if (arg == "--picks") {
            opt.picks.clear();
            for (const auto& item : split(value())) {
                if (item == "latest") {
                    opt.picks.push_back(BasisStoreOptions::Pick::Latest);
                } else if (item == "nearest") {
                    opt.picks.push_back(BasisStoreOptions::Pick::Nearest);
                } else {
                    pb::usageError(kUsage, "--picks takes latest and nearest");
                }
            }
        } else if (arg == "--train") {
            opt.train = parseCount(arg, value(), 1);
        } else if (arg == "--held-out") {
            opt.held_out = parseCount(arg, value(), 1);
        } else if (arg == "--reps") {
            opt.reps = parseCount(arg, value(), 1);
        } else if (arg == "--capacity") {
            opt.capacity = parseCount(arg, value(), 1);
        } else if (arg == "--time-limit") {
            opt.time_limit = parseNumber(arg, value(), true);
        } else {
            pb::usageError(kUsage, "unknown argument " + arg);
        }
    }
    if (opt.common.path.empty() == opt.lpseq.empty()) {
        pb::usageError(kUsage, "give one model file or one --lpseq directory");
    }
    if (opt.common.repeats != 1) {
        pb::usageError(kUsage, "--repeats is not supported: use --reps");
    }
    if (opt.eps.empty() || opt.shares.empty() || opt.picks.empty()) {
        pb::usageError(kUsage, "--eps, --shares and --picks need at least one value");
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

/// User-space instructions of this thread and the threads it starts.
class InstrCounter {
public:
    InstrCounter() {
        perf_event_attr a{};
        a.type = PERF_TYPE_HARDWARE;
        a.size = sizeof(a);
        a.config = PERF_COUNT_HW_INSTRUCTIONS;
        a.disabled = 1;
        a.inherit = 1;
        a.exclude_kernel = 1;
        a.exclude_hv = 1;
        fd_ = static_cast<int>(syscall(SYS_perf_event_open, &a, 0, -1, -1, 0));
        if (fd_ < 0) {
            std::fprintf(stderr, "Note: perf_event_open refused, instructions read -1\n");
        }
    }
    ~InstrCounter() {
        if (fd_ >= 0) {
            close(fd_);
        }
    }
    InstrCounter(const InstrCounter&) = delete;
    InstrCounter& operator=(const InstrCounter&) = delete;

    void start() {
        if (fd_ >= 0) {
            ioctl(fd_, PERF_EVENT_IOC_RESET, 0);
            ioctl(fd_, PERF_EVENT_IOC_ENABLE, 0);
        }
    }
    long long stop() {
        long long v = -1;
        if (fd_ >= 0) {
            ioctl(fd_, PERF_EVENT_IOC_DISABLE, 0);
            if (read(fd_, &v, sizeof(v)) != sizeof(v)) {
                v = -1;
            }
        }
        return v;
    }

private:
    int fd_ = -1;
};

/// One solve's answer, cold or through a store.
struct Solve {
    LpResult result;
    Real violation = 0.0;
    BasisStoreResult store;  // the store arm's
    double seconds = 0.0;
    long long instructions = -1;
    std::uint64_t work = 0;  // the cold arm's W; the store arm's is store.work
};

DualSimplexOptions dualOptions(double time_limit) {
    DualSimplexOptions o;
    o.max_solve_seconds = time_limit;
    o.actual_work_counter = true;  // the cold arm's W, as the store opens it
    return o;
}

/// The cold arm, as the header describes it; mirrors BasisStore::solve()'s
/// path for a member without a stored basis, less the store.
Solve coldSolve(const LpProblem& model, double time_limit) {
    // One deadline over every solve of the call, as BasisStore::solve() sets.
    DualSimplexOptions options = dualOptions(time_limit);
    options.deadline = options.deadline.limitBy(Deadline::after(options.max_solve_seconds));
    options.max_solve_seconds = -1.0;
    Solve s;
    Presolver presolver;
    presolver.setOptions(PresolveOptions::dualSimplex());
    const LpProblem reduced = presolver.presolve(model);
    const bool presolved = !presolver.isInfeasible() && (presolver.stats().vars_removed > 0 ||
                                                         presolver.stats().rows_removed > 0);
    const LpProblem& work = presolved ? reduced : model;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(work);
    s.result = solver.solve();
    s.work = solver.solveWork();
    if (s.result.status != Status::Optimal) {
        return s;
    }
    std::vector<Real> x = solver.getPrimalValues();
    if (presolved) {
        const std::vector<Real> reduced_x = x;
        x = presolver.postsolve(reduced_x);
        const Real miss = pointHoldsModel(model, x) ? 0.0 : pointViolation(model, x);
        const Real reduced_miss = miss > 0.0 ? pointViolation(work, reduced_x) : 0.0;
        if (miss > reduced_miss + 1e-6) {
            DualSimplexSolver again;
            again.setVerbose(false);
            again.setOptions(options);
            again.load(model);
            const LpResult res = again.solve();
            s.result.status = res.status;
            s.result.iterations += res.iterations;
            s.work += again.solveWork();
            if (res.status != Status::Optimal) {
                return s;
            }
            x = again.getPrimalValues();
        }
    }
    s.result.objective = model.obj_offset;
    for (Index j = 0; j < model.num_cols; ++j) {
        s.result.objective += model.obj[j] * x[j];
    }
    s.violation = pointHoldsModel(model, x) ? 0.0 : pointViolation(model, x);
    return s;
}

template <typename F>
void timed(InstrCounter& counter, Solve& s, F&& f) {
    counter.start();
    s.seconds = pb::secondsOf(std::forward<F>(f));
    s.instructions = counter.stop();
}

/// Member `k` of the family of `base`, as the header describes it.
LpProblem familyMember(const LpProblem& base, int k, double eps) {
    LpProblem lp = base;
    std::mt19937_64 rng(648000u + static_cast<unsigned>(k));
    std::normal_distribution<double> normal(0.0, 1.0);
    for (auto& c : lp.obj) {
        const double xi = normal(rng);
        if (c != 0.0) {
            c *= 1.0 + eps * xi;
        }
    }
    const auto relax = [&](Real& lo, Real& up) {
        const double step = eps * std::abs(normal(rng));
        if (lo == up) {
            return;
        }
        if (std::isfinite(lo)) {
            lo -= step * std::max<Real>(std::abs(lo), 1.0);
        }
        if (std::isfinite(up)) {
            up += step * std::max<Real>(std::abs(up), 1.0);
        }
    };
    for (Index i = 0; i < lp.num_rows; ++i) {
        relax(lp.row_lower[i], lp.row_upper[i]);
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        relax(lp.col_lower[j], lp.col_upper[j]);
    }
    return lp;
}

const char* pickName(BasisStoreOptions::Pick p) {
    return p == BasisStoreOptions::Pick::Latest ? "latest" : "nearest";
}

struct Config {
    BasisStoreOptions options;
    std::string name;  // share/pick
};

constexpr const char* kHeader =
    "instance,block,eps,member,arm,config,rep,status,objective,obj_rel_diff,violation,check,"
    "iterations,warm_iterations,cap,key_matched,warm_started,guard_fired,resolved,picked_age,"
    "pick_distance,seconds,instructions,work,warm_work,work_cap,fired,rows,cols,nnz,"
    "warm_setup_work";

class Report {
public:
    Report(std::string instance, std::string csv)
        : instance_(std::move(instance)), csv_(std::move(csv)) {
        std::printf("%s\n", kHeader);
    }

    /// One row; `cold` is the paired cold solve a store row is checked
    /// against (null for a cold row, which must end proven).
    void add(const std::string& block, double eps, int member, const std::string& config, int rep,
             const LpProblem& lp, const Solve& s, const Solve* cold, bool is_store) {
        const Real obj = s.result.objective;
        bool ok = s.result.status == Status::Optimal || s.result.status == Status::Infeasible ||
                  s.result.status == Status::Unbounded;
        double rel = 0.0;
        if (cold != nullptr) {
            const Real ref = cold->result.objective;
            rel = std::abs(obj - ref) / std::max<Real>(1.0, std::abs(ref));
            ok = ok && s.result.status == cold->result.status &&
                 (s.result.status != Status::Optimal || rel <= 1e-6);
        }
        failed_ = failed_ || !ok;
        const BasisStoreResult& b = s.store;
        const std::uint64_t work = is_store ? b.work : s.work;
        const char* fired = "none";
        if (b.warm_skipped) {
            fired = "skip";
        } else if (b.guard_fired) {
            fired = b.work_cap_fired ? "work" : "iter";
        }
        char buf[1024];
        std::snprintf(
            buf, sizeof(buf),
            "%s,%s,%g,%d,%s,%s,%d,%s,%.12g,%.3g,%.3g,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.4g,%.6g,"
            "%lld,%llu,%llu,%llu,%s,%d,%d,%d,%llu",
            instance_.c_str(), block.c_str(), eps, member, is_store ? "store" : "cold",
            is_store ? config.c_str() : "-", rep, statusName(s.result.status), obj, rel,
            s.violation, ok ? "ok" : "fail", s.result.iterations, b.warm_iterations, b.cap,
            b.key_matched ? 1 : 0, b.warm_started ? 1 : 0, b.guard_fired ? 1 : 0,
            b.resolved_without_presolve ? 1 : 0, b.picked_age, b.pick_distance, s.seconds,
            s.instructions, static_cast<unsigned long long>(work),
            static_cast<unsigned long long>(b.warm_work),
            static_cast<unsigned long long>(b.work_cap), fired, lp.num_rows, lp.num_cols,
            lp.matrix.numNonzeros(), static_cast<unsigned long long>(b.warm_setup_work));
        lines_.emplace_back(buf);
        std::printf("%s\n", buf);
        std::fflush(stdout);
        if (block != "train") {
            auto& t = samples_[{block, eps, member, is_store ? config : std::string("cold")}];
            t.seconds.push_back(s.seconds);
            t.instructions.push_back(static_cast<double>(s.instructions));
            t.work.push_back(static_cast<double>(work));
        }
    }

    /// Appends the rows to --csv and prints the summary.
    [[nodiscard]] bool finish() const {
        appendCsv();
        // (block, eps, config) -> per-member wall, instruction and W ratios.
        std::map<std::tuple<std::string, double, std::string>, Samples> ratios;
        for (const auto& [key, t] : samples_) {
            const auto& [block, eps, member, config] = key;
            if (config == "cold") {
                continue;
            }
            const auto cold = samples_.find({block, eps, member, std::string("cold")});
            if (cold == samples_.end()) {
                continue;
            }
            auto& r = ratios[{block, eps, config}];
            r.seconds.push_back(median(t.seconds) / median(cold->second.seconds));
            // -1 instructions (perf_event_open refused) gives nan, not 1.
            r.instructions.push_back(
                ratio(median(t.instructions), median(cold->second.instructions)));
            r.work.push_back(ratio(median(t.work), median(cold->second.work)));
        }
        std::fprintf(stderr,
                     "summary: instance,block,eps,config,members,wall_geomean,"
                     "instr_geomean,work_geomean,wall_max\n");
        for (const auto& [key, r] : ratios) {
            const auto& [block, eps, config] = key;
            std::fprintf(stderr, "summary: %s,%s,%g,%s,%zu,%.3f,%.3f,%.3f,%.3f\n",
                         instance_.c_str(), block.c_str(), eps, config.c_str(), r.seconds.size(),
                         geomean(r.seconds), geomean(r.instructions), geomean(r.work),
                         *std::max_element(r.seconds.begin(), r.seconds.end()));
        }
        return !failed_;
    }

private:
    /// One arm's samples over reps, or a config's ratios over members.
    struct Samples {
        std::vector<double> seconds;
        std::vector<double> instructions;
        std::vector<double> work;
    };
    /// a / b, nan unless both are positive.
    static double ratio(double a, double b) { return a > 0.0 && b > 0.0 ? a / b : std::nan(""); }
    static double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }
    static double geomean(const std::vector<double>& v) {
        double s = 0.0;
        for (const double x : v) {
            s += std::log(x);
        }
        return std::exp(s / static_cast<double>(v.size()));
    }
    void appendCsv() const {
        if (csv_.empty()) {
            return;
        }
        bool fresh = true;
        {
            std::ifstream in(csv_);
            std::string first;
            if (in && std::getline(in, first)) {
                fresh = false;
                if (first != kHeader) {
                    std::fprintf(stderr, "Error: %s has other columns than this run's\n",
                                 csv_.c_str());
                    std::exit(pb::kExitUsage);
                }
            }
        }
        std::ofstream out(csv_, std::ios::app);
        if (!out) {
            std::fprintf(stderr, "Error: cannot write %s\n", csv_.c_str());
            std::exit(pb::kExitUsage);
        }
        if (fresh) {
            out << kHeader << '\n';
        }
        for (const auto& line : lines_) {
            out << line << '\n';
        }
    }

    std::string instance_;
    std::string csv_;
    std::vector<std::string> lines_;
    std::map<std::tuple<std::string, double, int, std::string>, Samples> samples_;
    bool failed_ = false;
};

/// Solves `lp` cold and by a copy of each of `stores`, --reps times, paired
/// and interleaved as the header describes, and reports every solve.
void measure(const Options& opt, InstrCounter& counter, Report& report, const std::string& block,
             double eps, int member, const LpProblem& lp, const std::vector<BasisStore>& stores,
             const std::vector<Config>& configs) {
    const DualSimplexOptions options = dualOptions(opt.time_limit);
    const auto arms = static_cast<int>(stores.size()) + 1;
    for (int rep = 0; rep < opt.reps; ++rep) {
        std::vector<Solve> solves(static_cast<std::size_t>(arms));
        for (int a = 0; a < arms; ++a) {
            const int arm = (member + rep) % 2 == 0 ? a : arms - 1 - a;
            Solve& s = solves[static_cast<std::size_t>(arm)];
            if (arm == 0) {
                timed(counter, s, [&] { s = coldSolve(lp, opt.time_limit); });
                continue;
            }
            BasisStore store = stores[static_cast<std::size_t>(arm - 1)];  // untimed copy
            timed(counter, s, [&] { s.store = store.solve(lp, options); });
            s.result = s.store.result;
            s.violation = s.store.violation;
        }
        report.add(block, eps, member, "-", rep, lp, solves[0], nullptr, false);
        for (int arm = 1; arm < arms; ++arm) {
            report.add(block, eps, member, configs[static_cast<std::size_t>(arm - 1)].name, rep, lp,
                       solves[static_cast<std::size_t>(arm)], &solves[0], true);
        }
    }
}

void runFamilies(const Options& opt, const LpProblem& base, InstrCounter& counter, Report& report) {
    std::vector<Config> configs;
    for (const double share : opt.shares) {
        for (const auto pick : opt.picks) {
            Config c;
            c.options.capacity = opt.capacity;
            c.options.guard_share = share;
            c.options.pick = pick;
            char name[64];
            std::snprintf(name, sizeof(name), "%g/%s", share, pickName(pick));
            c.name = name;
            configs.push_back(c);
        }
    }
    const DualSimplexOptions options = dualOptions(opt.time_limit);
    for (const double eps : opt.eps) {
        std::vector<BasisStore> stores;
        for (const auto& c : configs) {
            stores.emplace_back(c.options);
        }
        for (int k = 0; k < opt.train; ++k) {
            const LpProblem lp = familyMember(base, k, eps);
            Solve cold;
            timed(counter, cold, [&] { cold = coldSolve(lp, opt.time_limit); });
            report.add("train", eps, k, "-", 0, lp, cold, nullptr, false);
            for (std::size_t c = 0; c < stores.size(); ++c) {
                Solve s;
                timed(counter, s, [&] { s.store = stores[c].solve(lp, options); });
                s.result = s.store.result;
                s.violation = s.store.violation;
                report.add("train", eps, k, configs[c].name, 0, lp, s, &cold, true);
            }
        }
        for (int k = opt.train; k < opt.train + opt.held_out; ++k) {
            measure(opt, counter, report, "heldout", eps, k, familyMember(base, k, eps), stores,
                    configs);
        }
    }
    const std::vector<Config> first{configs.front()};
    measure(opt, counter, report, "newkey", 0.0, 0, base, {BasisStore(first[0].options)}, first);
}

void runSequence(const Options& opt, InstrCounter& counter, Report& report) {
    lpseq::checkManifest(opt.lpseq);
    LpProblem lp = lpseq::readMaster(opt.lpseq + "/master_0000.mps");
    std::vector<LpProblem> members;
    {
        std::ifstream ops(opt.lpseq + "/ops.txt");
        if (!ops) {
            lpseq::fail(opt.lpseq + "/ops.txt: cannot read");
        }
        members.push_back(lp);  // the first solve is of the master
        lpseq::Op op;
        bool first = true;
        while (lpseq::readOp(ops, lp.num_rows, lp.num_cols, op)) {
            if (op.kind == lpseq::OpKind::Solve) {
                if (!first) {
                    members.push_back(lp);
                }
                first = false;
                continue;
            }
            lpseq::applyToMirror(op, lp);
        }
    }
    Config config;
    config.options.capacity = opt.capacity;
    config.options.guard_share = opt.shares.front();
    config.options.pick = opt.picks.front();
    char name[64];
    std::snprintf(name, sizeof(name), "%g/%s", opt.shares.front(), pickName(opt.picks.front()));
    config.name = name;
    const DualSimplexOptions options = dualOptions(opt.time_limit);
    // One copy of the store alive at a time: a column-generation sequence
    // adds a key at most solves, so a copy per member would grow as its square.
    BasisStore store(config.options);
    for (std::size_t k = 0; k < members.size(); ++k) {
        measure(opt, counter, report, "seq", 0.0, static_cast<int>(k), members[k], {store},
                {config});
        (void)store.solve(members[k], options);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    InstrCounter counter;
    try {
        if (!opt.lpseq.empty()) {
            const std::string instance =
                opt.common.name.empty() ? pb::instanceName(opt.lpseq) : opt.common.name;
            Report report(instance, opt.common.csv);
            runSequence(opt, counter, report);
            return report.finish() ? pb::kExitOk : pb::kExitCheckFailed;
        }
        const std::string instance =
            opt.common.name.empty() ? pb::instanceName(opt.common.path) : opt.common.name;
        const LpProblem base = pb::readOrExit(opt.common);
        Report report(instance, opt.common.csv);
        runFamilies(opt, base, counter, report);
        return report.finish() ? pb::kExitOk : pb::kExitCheckFailed;
    } catch (const lpseq::FormatError& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return pb::kExitUsage;
    }
}
