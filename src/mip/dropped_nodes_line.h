#pragma once

#include "mipx/core.h"
#include "mipx/mip_stats.h"

#include <array>
#include <cstdio>
#include <span>
#include <string>

namespace mipx {

/// The log line on nodes dropped without an LP verdict. The lowest bound among
/// them may lie past the optimum, as any one node's may, so the line ends on
/// `search_bound`, the search's own as the result reports it. Both are of the
/// minimization the solver runs; `obj_sign` takes them to the model's sense
/// (#998). The search is the current run's: after a root restart the result may
/// report the first root's better bound.
inline std::string droppedNodesLine(Int no_verdict, Int time_limit, Real dropped_bound,
                                    Real search_bound, Real obj_sign) {
    std::array<char, 256> line{};
    std::snprintf(line.data(), line.size(),
                  "Search incomplete: %d node(s) dropped without an LP verdict, %d at the time "
                  "limit, the lowest at %.10g; search bound %.10g\n",
                  no_verdict, time_limit, obj_sign * dropped_bound, obj_sign * search_bound);
    return line.data();
}

/// The log line that says which solve dropped them, and on what status (#1207).
inline std::string nodeDropReasonsLine(std::span<const NodeDropCount> drops) {
    const auto place = [](NodeDropPlace at) {
        switch (at) {
            case NodeDropPlace::NodeLp:
                return "the node LP";
            case NodeDropPlace::TreePresolveLp:
                return "the LP after tree presolve";
            case NodeDropPlace::CutBackOutLp:
                return "the LP after backing out tree cuts";
            case NodeDropPlace::IntegralPoint:
                return "the completion of an integral point";
            case NodeDropPlace::PointAboveBound:
                return "a solution worse than the node's bound";
        }
        return "an unknown place";
    };
    const auto reason = [](Status status) {
        switch (status) {
            case Status::Optimal:
                return "no acceptable solution";
            case Status::Infeasible:
                return "infeasible";
            case Status::Unbounded:
                return "unbounded";
            case Status::IterLimit:
                return "iteration limit";
            case Status::TimeLimit:
                return "time limit";
            case Status::NodeLimit:
                return "node limit";
            case Status::Error:
                return "error";
            case Status::ObjectiveCutoff:
                return "objective cutoff";
        }
        return "unknown status";
    };
    std::string line = "Dropped nodes:";
    const char* separator = " ";
    for (const auto& drop : drops) {
        line += separator;
        line += std::to_string(drop.nodes) + " at " + place(drop.place);
        if (drop.place != NodeDropPlace::PointAboveBound) {
            line += std::string(" (") + reason(drop.status) + ")";
        }
        separator = ", ";
    }
    return line + "\n";
}

}  // namespace mipx
