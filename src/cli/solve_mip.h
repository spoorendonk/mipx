#pragma once

/// @file solve_mip.h

#include "mipx/logger.h"
#include "mipx/lp_problem.h"
#include "options.h"

namespace mipx::cli {

/// Solve the MIP `lp` and report it. Returns the exit code.
int solveMip(const CliOptions& o, const LpProblem& lp, const PresolveOptions& presolve,
             Logger& log);

}  // namespace mipx::cli
