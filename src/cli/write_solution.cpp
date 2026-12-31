#include "write_solution.h"

#include <cstddef>
#include <cstdio>

namespace mipx::cli {

bool writeSolution(const std::string& path, const char* status, std::optional<double> objective,
                   const LpProblem& model, const std::vector<Real>* point) {
    FILE* out = std::fopen(path.c_str(), "w");
    if (out == nullptr) {
        return false;
    }
    std::fprintf(out, "Status: %s\n", status);
    if (objective) {
        std::fprintf(out, "Objective: %.17g\n", *objective);
    } else {
        std::fprintf(out, "Objective: none\n");
    }
    const Index n = point != nullptr ? model.num_cols : 0;
    std::fprintf(out, "Columns: %d\n", static_cast<int>(n));
    for (Index j = 0; j < n; ++j) {
        const auto at = static_cast<std::size_t>(j);
        const std::string name =
            at < model.col_names.size() ? model.col_names[at] : "C" + std::to_string(j);
        std::fprintf(out, "%s %.17g\n", name.c_str(), (*point)[at]);
    }
    const bool failed = std::ferror(out) != 0;
    return std::fclose(out) == 0 && !failed;
}

}  // namespace mipx::cli
