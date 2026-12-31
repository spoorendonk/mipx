#pragma once

/// @file write_solution.h

#include "mipx/lp_problem.h"

#include <optional>
#include <string>
#include <vector>

namespace mipx::cli {

/// --write-solution: the summary's status and objective, then one
/// "name value" line per column of the model as loaded, so a caller can
/// check the point against that model itself (#672). Values are %.17g, which
/// reads back as the same double. With no point, no column lines follow.
/// Returns false when the file cannot be written.
bool writeSolution(const std::string& path, const char* status, std::optional<double> objective,
                   const LpProblem& model, const std::vector<Real>* point);

}  // namespace mipx::cli
