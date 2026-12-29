// mipx-gpu-jump-bench: the GPU feasibility jump against the CPU's (#1104).
//
// Reads a model, presolves it with a MIP solve's root options, and runs on the reduced
// model, one after the other:
//   cpu_first  runPreRootFeasibilityJump up to its first point,
//   cpu        the same as a solve runs it, which goes on for a better point,
//   gpu        runGpuFeasibilityJump, which goes on until the limit.
// Each gets --seconds. One CSV row, objectives in the model's own sense. A model with
// semicontinuous columns, SOS or indicator constraints is refused. With --presolved the
// model is taken as it is.

#include "heuristics/gpu_jump.h"
#include "heuristics/pre_root_feasibility_jump.h"
#include "mipx/mip_solver.h"
#include "mipx/presolve.h"
#include "presolve_bench_common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>

namespace {

using mipx::Deadline;
using mipx::HeuristicSolution;
using mipx::heuristic_detail::GpuJumpOptions;
using mipx::heuristic_detail::JumpDevice;
using mipx::presolve_bench::kExitOk;
using mipx::presolve_bench::kExitUsage;

const std::string kUsage =
    "Usage: mipx-gpu-jump-bench MODEL [--name NAME] [--format auto|mps|lp] [--csv FILE]\n"
    "           [--seconds S] [--seed N] [--device metal|cpu-lanes]\n"
    "           [--searches N] [--steps N] [--work N] [--first] [--presolved]\n"
    "  --seconds S   limit of each of the three runs (3)\n"
    "  --searches N  searches at once (256)\n"
    "  --steps N     moves of a search in one call of the kernel\n"
    "  --work N      matrix entries of a search's busiest lane in one call\n"
    "  --first       end the GPU run at its first point\n"
    "  --presolved   the model is presolved already\n";

struct Options {
    mipx::presolve_bench::CommonOptions common;
    GpuJumpOptions gpu;
    double seconds = 3.0;
    bool presolved = false;
};

Options parse(int argc, char** argv) {
    Options opt;
    opt.gpu.keep_going = true;
    for (int i = 1; i < argc; ++i) {
        if (mipx::presolve_bench::parseCommon(argc, argv, i, opt.common, kUsage)) {
            continue;
        }
        const std::string arg = argv[i];
        if (arg == "--first") {
            opt.gpu.keep_going = false;
            continue;
        }
        if (arg == "--presolved") {
            opt.presolved = true;
            continue;
        }
        if (i + 1 >= argc) {
            mipx::presolve_bench::usageError(kUsage, arg + " is unknown or needs a value");
        }
        const std::string value = argv[++i];
        if (arg == "--seconds") {
            opt.seconds = std::atof(value.c_str());
        } else if (arg == "--seed") {
            opt.gpu.seed = std::strtoull(value.c_str(), nullptr, 10);
        } else if (arg == "--searches") {
            opt.gpu.searches = std::atoi(value.c_str());
        } else if (arg == "--steps") {
            opt.gpu.steps_per_call = std::atoi(value.c_str());
        } else if (arg == "--work") {
            opt.gpu.work_per_call = std::atoi(value.c_str());
        } else if (arg == "--device" && (value == "metal" || value == "cpu-lanes")) {
            opt.gpu.device = value == "metal" ? JumpDevice::Metal : JumpDevice::CpuLanes;
        } else {
            mipx::presolve_bench::usageError(kUsage, "unknown option " + arg + " " + value);
        }
    }
    if (opt.common.path.empty() || !(opt.seconds > 0.0)) {
        mipx::presolve_bench::usageError(kUsage, "a model and a limit above 0 are needed");
    }
    return opt;
}

int run(const Options& opt) {
    namespace bench = mipx::presolve_bench;
    mipx::LpProblem model = mipx::readModel(opt.common.path, opt.common.format);
    if (mipx::hasAdvancedModelFeatures(model)) {
        std::fprintf(stderr, "Error: semi columns, SOS or indicator constraints\n");
        return kExitUsage;
    }
    // A solve minimizes.
    const double sign = model.sense == mipx::Sense::Maximize ? -1.0 : 1.0;
    if (sign < 0.0) {
        for (double& c : model.obj) {
            c = -c;
        }
        model.obj_offset = -model.obj_offset;
        model.sense = mipx::Sense::Minimize;
    }
    mipx::MipSolver defaults;
    mipx::Presolver presolver;
    presolver.setOptions(defaults.getRootPresolveOptions());
    const mipx::LpProblem reduced = opt.presolved ? model : presolver.presolve(model);
    if (presolver.isInfeasible() || reduced.num_cols == 0) {
        std::fprintf(stderr, "Error: presolve leaves nothing to search\n");
        return kExitUsage;
    }

    bench::Row row;
    row.add("instance",
            opt.common.name.empty() ? bench::instanceName(opt.common.path) : opt.common.name);
    row.addSizes("presolved", reduced);
    row.add("seed", std::to_string(opt.gpu.seed));
    row.addReal("limit", opt.seconds);
    // An objective, or nothing when there is no point.
    const auto addObjective = [&](const std::string& column, std::optional<double> objective) {
        if (objective) {
            row.addReal(column, sign * *objective);
        } else {
            row.add(column, std::string());
        }
    };
    const auto objectiveOf = [](const std::optional<HeuristicSolution>& point) {
        return point ? std::optional<double>(point->objective) : std::nullopt;
    };
    for (const bool first : {true, false}) {
        mipx::heuristic_detail::PreRootJumpResult cpu;
        const double seconds = bench::secondsOf([&] {
            cpu = mipx::heuristic_detail::runPreRootFeasibilityJump(
                reduced, opt.gpu.seed, Deadline::after(opt.seconds),
                defaults.getPreRootFeasibilityJumpFreshRetries(),
                defaults.getPreRootFeasibilityJumpFreshWork(), {},
                first ? 0 : defaults.getPreRootFeasibilityJumpObjectiveWork());
        });
        const std::string name = first ? "cpu_first" : "cpu";
        row.addInt(name + "_found", cpu.solution ? 1 : 0);
        row.addReal(name + "_seconds", seconds);
        addObjective(name + "_objective", objectiveOf(cpu.solution));
    }

    mipx::heuristic_detail::GpuJumpResult gpu;
    const double seconds = bench::secondsOf([&] {
        gpu = mipx::heuristic_detail::runGpuFeasibilityJump(reduced, opt.gpu,
                                                            Deadline::after(opt.seconds));
    });
    if (gpu.device.empty()) {
        std::fprintf(stderr, "Error: no such device in this build or on this machine\n");
        return kExitUsage;
    }
    row.add("device", gpu.device);
    row.addInt("gpu_found", gpu.solution ? 1 : 0);
    row.addReal("gpu_setup_seconds", gpu.setup_seconds);
    row.addReal("gpu_first_seconds", gpu.first_seconds);
    addObjective("gpu_first_objective", gpu.first_objective);
    row.addReal("gpu_seconds", seconds);
    addObjective("gpu_objective", objectiveOf(gpu.solution));
    row.addInt("searches", gpu.searches);
    row.add("calls", static_cast<long long>(gpu.calls));
    row.add("steps", static_cast<long long>(gpu.steps));
    row.add("minima", static_cast<long long>(gpu.minima));
    row.add("accepted", static_cast<long long>(gpu.accepted));
    row.add("refused", static_cast<long long>(gpu.refused));
    row.emit(opt.common.csv);
    return kExitOk;
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    try {
        return run(opt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return kExitUsage;
    }
}
