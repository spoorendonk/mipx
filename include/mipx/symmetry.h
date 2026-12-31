#pragma once

#include "mipx/lp_problem.h"

#include <cstddef>
#include <vector>

namespace mipx {

struct OrbitalFix {
    Index variable = -1;
    Index canonical = -1;
};

class SymmetryManager {
public:
    SymmetryManager() = default;

    /// Detect interchangeable integer columns: those with the same type, cost,
    /// bounds and entries.
    void detect(const LpProblem& problem);

    [[nodiscard]] bool hasSymmetry() const;
    [[nodiscard]] Index canonical(Index var) const;
    [[nodiscard]] const std::vector<std::vector<Index>>& orbits() const;
    [[nodiscard]] const std::vector<OrbitalFix>& orbitalFixes() const;
    /// What detection and the added rows took, in the units of a solve's
    /// total work.
    [[nodiscard]] double detectWorkUnits() const;
    [[nodiscard]] double cutWorkUnits() const;

    /// Add the row x_variable <= x_canonical for each orbital fix.
    [[nodiscard]] Index addSymmetryCuts(LpProblem& problem);

private:
    void detectByColumnSignature(const LpProblem& problem);

    /// Build canonical mapping and orbital fixes from orbits.
    void buildCanonicalMapping();

    std::vector<std::vector<Index>> orbits_;
    std::vector<Index> canonical_;
    std::vector<OrbitalFix> orbital_fixes_;
    double detect_steps_ = 0.0;
    double cut_steps_ = 0.0;
};

}  // namespace mipx
