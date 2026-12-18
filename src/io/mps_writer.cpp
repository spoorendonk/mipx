#include "mipx/io.h"

#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mipx {

namespace {

/// A ranged row is written as an L row at its upper bound or a G row at its
/// lower one, with |range| = up - lo; the reader rebuilds the other bound as
/// up - range or lo + range, and that subtraction or addition rounds. Pick the
/// form that gives the bound back exactly (L when both do), so a round trip
/// keeps the row as it was: lo = 1/3, up = 1e5 + 1/7 comes back right only as
/// G. Neither is exact only for bounds ~1e16 apart in magnitude, where L stays.
bool rangedAsGreater(Real lo, Real up) {
    const Real range = up - lo;
    return up - range != lo && lo + range == up;
}

std::vector<std::string> fillMpsNames(const std::vector<std::string>& supplied, Index count,
                                      char prefix) {
    std::unordered_set<std::string> reserved(supplied.begin(), supplied.end());
    std::vector<std::string> names = supplied;
    names.resize(count);
    for (Index i = 0; i < count; ++i) {
        if (names[i].empty()) {
            auto name = std::format("{}{}", prefix, i);
            while (!reserved.insert(name).second) {
                name += '_';
            }
            names[i] = std::move(name);
        }
    }
    return names;
}

std::string mpsName(const std::vector<std::string>& names, Index i, char prefix) {
    return i < static_cast<Index>(names.size()) && !names[i].empty()
               ? names[i]
               : std::format("{}{}", prefix, i);
}

}  // namespace

void writeMps(const std::string& filename, const LpProblem& input) {
    LpProblem linearized;
    const LpProblem* problem = &input;
    if (hasAdvancedModelFeatures(input)) {
        const auto sos2 =
            input.native_sos2.empty() ? Sos2Formulation::Pairwise : Sos2Formulation::Native;
        linearized = linearizeModelFeatures(input, sos2);
        problem = &linearized;
    }
    const bool native_sos = problem->hasNativeSos();
    const auto native_cols = native_sos ? fillMpsNames(problem->col_names, problem->num_cols, 'C')
                                        : std::vector<std::string>{};
    const auto native_rows = native_sos ? fillMpsNames(problem->row_names, problem->num_rows, 'R')
                                        : std::vector<std::string>{};
    const auto& col_names = native_sos ? native_cols : problem->col_names;
    const auto& row_names = native_sos ? native_rows : problem->row_names;
    std::ofstream out(filename);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + filename);
    }

    // Every value is written with all of its digits: the stream default of 6
    // significant digits turned an objective constant of 11.638929066 into
    // 11.6389. (Ranged rows also need the right form; see rangedAsGreater.)
    out.precision(std::numeric_limits<Real>::max_digits10);

    // The objective row needs a name no constraint has: the reader maps names
    // to rows, and a constraint called "obj" would otherwise swallow the
    // objective's coefficients and its constant.
    std::string obj_name = "obj";
    {
        const std::unordered_set<std::string> taken(row_names.begin(), row_names.end());
        // Unnamed rows are written as R<i>, which never starts with "obj".
        while (taken.contains(obj_name)) {
            obj_name += '_';
        }
    }

    out << "NAME          " << problem->name << '\n';

    // Two-line form, which fixed- and free-format readers both accept.
    if (problem->sense == Sense::Maximize) {
        out << "OBJSENSE\n    MAX\n";
    }

    // ROWS section.
    out << "ROWS\n";
    out << " N  " << obj_name << '\n';
    for (Index i = 0; i < problem->num_rows; ++i) {
        Real lo = problem->row_lower[i];
        Real up = problem->row_upper[i];
        char sense;
        if (lo == up) {
            sense = 'E';
        } else if (lo <= -kInf) {
            sense = 'L';
        } else if (up >= kInf) {
            sense = 'G';
        } else {
            // Ranged: written with RANGES, as L or G (see rangedAsGreater).
            sense = rangedAsGreater(lo, up) ? 'G' : 'L';
        }
        const auto name = mpsName(row_names, i, 'R');
        out << " " << sense << "  " << name << '\n';
    }

    // COLUMNS section.
    out << "COLUMNS\n";
    bool in_int = false;
    for (Index j = 0; j < problem->num_cols; ++j) {
        bool is_int =
            (j < static_cast<Index>(problem->col_type.size())) &&
            (problem->col_type[j] == VarType::Integer || problem->col_type[j] == VarType::Binary);

        if (is_int && !in_int) {
            out << "    INTMARK   'MARKER'                 'INTORG'\n";
            in_int = true;
        } else if (!is_int && in_int) {
            out << "    INTMARK   'MARKER'                 'INTEND'\n";
            in_int = false;
        }

        const auto col_name = mpsName(col_names, j, 'C');

        const Real cost = j < static_cast<Index>(problem->obj.size()) ? problem->obj[j] : 0.0;
        bool declared = false;
        if (native_sos || cost != 0.0) {
            out << "    " << col_name << "  " << obj_name << "  " << cost << '\n';
            declared = true;
        }

        // Matrix coefficients for this column.
        // Need column access — iterate rows.
        for (Index i = 0; i < problem->num_rows; ++i) {
            Real val = problem->matrix.coeff(i, j);
            if (val != 0.0) {
                const auto row_name = mpsName(row_names, i, 'R');
                out << "    " << col_name << "  " << row_name << "  " << val << '\n';
                declared = true;
            }
        }
        // An empty column too: BOUNDS or SOS may name it, and only a line here
        // makes it an integer one.
        if (!declared) {
            out << "    " << col_name << "  " << obj_name << "  0\n";
        }
    }
    if (in_int) {
        out << "    INTMARK   'MARKER'                 'INTEND'\n";
    }

    // RHS section. The objective constant goes on the objective row negated,
    // the convention mps_reader.cpp reads it with (issue #207).
    out << "RHS\n";
    if (problem->obj_offset != 0.0) {
        out << "    rhs  " << obj_name << "  " << -problem->obj_offset << '\n';
    }
    for (Index i = 0; i < problem->num_rows; ++i) {
        Real lo = problem->row_lower[i];
        Real up = problem->row_upper[i];
        Real rhs;
        if (lo == up) {
            rhs = lo;
        } else if (lo <= -kInf) {
            rhs = up;
        } else if (up >= kInf) {
            rhs = lo;
        } else {
            // Ranged: the RHS is the bound the row's sense names.
            rhs = rangedAsGreater(lo, up) ? lo : up;
        }
        if (rhs != 0.0) {
            const auto name = mpsName(row_names, i, 'R');
            out << "    rhs  " << name << "  " << rhs << '\n';
        }
    }

    // RANGES section.
    bool has_ranges = false;
    for (Index i = 0; i < problem->num_rows; ++i) {
        Real lo = problem->row_lower[i];
        Real up = problem->row_upper[i];
        if (lo > -kInf && up < kInf && lo != up) {
            if (!has_ranges) {
                out << "RANGES\n";
                has_ranges = true;
            }
            const auto name = mpsName(row_names, i, 'R');
            out << "    rng  " << name << "  " << (up - lo) << '\n';
        }
    }

    // BOUNDS section.
    bool has_bounds = false;
    for (Index j = 0; j < problem->num_cols; ++j) {
        Real lo = j < static_cast<Index>(problem->col_lower.size()) ? problem->col_lower[j] : 0.0;
        Real up = j < static_cast<Index>(problem->col_upper.size()) ? problem->col_upper[j] : kInf;
        VarType type = j < static_cast<Index>(problem->col_type.size()) ? problem->col_type[j]
                                                                        : VarType::Continuous;

        const auto col_name = mpsName(col_names, j, 'C');

        // Between integer markers no bound at all means [0, 1], so an integer
        // column that is [0, inf) says so with a PL (#877).
        const bool bare_integer = type == VarType::Integer && lo == 0.0 && up == kInf;
        bool default_bounds = (lo == 0.0 && up == kInf) && !bare_integer;
        if (type == VarType::Binary) {
            if (!has_bounds) {
                out << "BOUNDS\n";
                has_bounds = true;
            }
            out << " BV bnd  " << col_name << '\n';
            if (native_sos && (lo != 0.0 || up != 1.0)) {
                out << " LO bnd  " << col_name << "  " << lo << '\n'
                    << " UP bnd  " << col_name << "  " << up << '\n';
            }
        } else if (lo == up) {
            if (!has_bounds) {
                out << "BOUNDS\n";
                has_bounds = true;
            }
            out << " FX bnd  " << col_name << "  " << lo << '\n';
        } else if (!default_bounds) {
            if (!has_bounds) {
                out << "BOUNDS\n";
                has_bounds = true;
            }
            if (bare_integer) {
                out << " PL bnd  " << col_name << '\n';
            } else if (lo == -kInf && up == kInf) {
                out << " FR bnd  " << col_name << '\n';
            } else {
                if (lo != 0.0) {
                    out << " LO bnd  " << col_name << "  " << lo << '\n';
                }
                if (up != kInf) {
                    out << " UP bnd  " << col_name << "  " << up << '\n';
                }
            }
        }
    }

    if (native_sos) {
        out << "SOS\n";
        const auto writeSets = [&](const auto& sets, Int type) {
            for (std::size_t i = 0; i < sets.size(); ++i) {
                out << " S" << type << " native_sos" << type << '_' << i << '\n';
                const auto& members = sets[i];
                // Explicit weights preserve order even for columns named S1 or S2.
                for (std::size_t position = 0; position < members.size(); ++position) {
                    out << "    " << col_names[members[position]] << "  " << position + 1 << '\n';
                }
            }
        };
        writeSets(problem->native_sos2, 2);
        writeSets(problem->native_sos1, 1);
    }
    out << "ENDATA\n";
}

}  // namespace mipx
