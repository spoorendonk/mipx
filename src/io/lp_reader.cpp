#include "mipx/io.h"

#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace mipx {

namespace {

enum class LpSection { None, Objective, Constraints, Bounds, General, Binary, End };

std::string toLower(std::string s) {
    for (auto& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

LpSection parseLpSection(const std::string& line) {
    // One space between words, however the header is indented and spaced.
    std::istringstream words(toLower(line));
    std::string lower;
    std::string word;
    while (words >> word) {
        lower += (lower.empty() ? "" : " ") + word;
    }
    // Remove trailing colon and whitespace.
    while (!lower.empty() && (lower.back() == ':' || lower.back() == ' ')) {
        lower.pop_back();
    }

    if (lower == "minimize" || lower == "minimum" || lower == "min") {
        return LpSection::Objective;
    }
    if (lower == "maximize" || lower == "maximum" || lower == "max") {
        return LpSection::Objective;
    }
    if (lower == "subject to" || lower == "such that" || lower == "st" || lower == "s.t." ||
        lower == "subject to:" || lower == "lazy constraints" || lower == "user cuts") {
        // Lazy constraints and user cuts are read as ordinary constraints.
        return LpSection::Constraints;
    }
    if (lower == "bounds") {
        return LpSection::Bounds;
    }
    if (lower == "general" || lower == "generals" || lower == "gen") {
        return LpSection::General;
    }
    if (lower == "binary" || lower == "binaries" || lower == "bin") {
        return LpSection::Binary;
    }
    if (lower == "end") {
        return LpSection::End;
    }
    return LpSection::None;
}

// CPLEX LP also spells the inequalities "=<" and "=>".
bool isLessEqual(const std::string& s) {
    return s == "<=" || s == "<" || s == "=<";
}

bool isGreaterEqual(const std::string& s) {
    return s == ">=" || s == ">" || s == "=>";
}

bool isSenseIndicator(const std::string& s) {
    return isLessEqual(s) || isGreaterEqual(s) || s == "=";
}

/// A token with an operator's character that is no sense: ">==", or "x<=3",
/// as the tokenizer needs whitespace around operators. No name may have one.
bool isUnknownSense(const std::string& s) {
    return !isSenseIndicator(s) && s.find_first_of("<>=") != std::string::npos;
}

bool isLabel(const std::string& s) {
    return s.ends_with(':');
}

/// Parse a number, optionally signed with '+', or an infinity spelled the way
/// std::from_chars accepts it ("inf", "-infinity", ...). Returns nullopt for
/// anything else, rather than the 0.0 an unchecked from_chars would leave behind.
std::optional<Real> parseNumber(std::string_view tok) {
    if (tok.size() > 1 && tok.front() == '+') {
        tok.remove_prefix(1);
    }
    Real value = 0.0;
    auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), value);
    // NaN is no value, so "nan" stays available as a column name.
    if (ec != std::errc{} || ptr != tok.data() + tok.size() || std::isnan(value)) {
        return std::nullopt;
    }
    return value;
}

bool isNumber(const std::string& s) {
    return parseNumber(s).has_value();
}

/// A number no coefficient or constant can be: an infinity, or one that a Real
/// cannot hold ("1e400"), which parseNumber does not take for a number.
bool isOutOfRange(std::string_view tok) {
    if (tok.size() > 1 && tok.front() == '+') {
        tok.remove_prefix(1);
    }
    Real value = 0.0;
    const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), value);
    return ptr == tok.data() + tok.size() &&
           (ec == std::errc::result_out_of_range || (ec == std::errc{} && std::isinf(value)));
}

/// Whether `tok` starts a term right after another in the expression `before`,
/// with no '+' or '-' between them. A name may only follow its coefficient, and
/// a number may carry its own sign, as in "2 x -3 y".
bool lacksOperator(const std::vector<std::string>& before, const std::string& tok) {
    const auto isOperator = [](const std::string& s) { return s == "+" || s == "-"; };
    if (before.empty() || isOperator(before.back()) || isOperator(tok)) {
        return false;
    }
    if (isNumber(before.back())) {
        return isNumber(tok);
    }
    return !((tok.starts_with('-') || tok.starts_with('+')) && isNumber(tok));
}

struct Expression {
    std::vector<std::pair<std::string, Real>> terms;  // (name, coefficient)
    Real constant = 0.0;                              // the sum of the numbers without a name
};

/// Parse a linear expression like "2 x1 + 3 x2 - x3 + 4".
Expression parseExpression(const std::vector<std::string>& tokens) {
    Expression expr;
    Real sign = 1.0;

    for (size_t pos = 0; pos < tokens.size(); ++pos) {
        const auto& tok = tokens[pos];
        if (tok == "+" || tok == "-") {
            sign = tok == "-" ? -sign : sign;  // "- - 5" is 5
            continue;
        }
        const auto number = parseNumber(tok);
        const Real value = sign * number.value_or(1.0);
        sign = 1.0;
        if (!number) {
            expr.terms.emplace_back(tok, value);
        } else if (pos + 1 < tokens.size() && tokens[pos + 1] != "+" && tokens[pos + 1] != "-") {
            // takeTerm lets only a name follow a number without an operator.
            ++pos;
            expr.terms.emplace_back(tokens[pos], value);
        } else {
            expr.constant += value;
        }
    }
    return expr;
}

/// A constraint as far as it has been read. It may run over several lines, so
/// it is taken a token at a time and only parsed once its right-hand side is in.
struct OpenConstraint {
    size_t line = 0;  // the line it starts on; 0 while none is open
    std::string name;
    std::vector<std::string> lhs;
    std::string sense;     // empty until it is read
    std::string rhs_sign;  // a sign that stands apart from its number: "- 3"
};

/// A column name in a bounds line: anything that is neither a number nor an
/// operator.
bool isBoundName(const std::string& tok) {
    return !isSenseIndicator(tok) && !parseNumber(tok);
}

struct BoundLine {
    std::string name;
    std::optional<Real> lower;
    std::optional<Real> upper;
};

/// Recognise one line of the Bounds section, or return nullopt when it matches
/// none of the forms:
///   x free | x <= u | x >= l | x = v | l <= x | u >= x | v = x | l <= x <= u
/// ('<' and '=<' are read as '<=', '>' and '=>' as '>=').
std::optional<BoundLine> parseBoundLine(const std::vector<std::string>& tokens) {
    const auto isLe = isLessEqual;
    const auto isGe = isGreaterEqual;

    if (tokens.size() == 2 && isBoundName(tokens[0]) && toLower(tokens[1]) == "free") {
        return BoundLine{tokens[0], -kInf, kInf};
    }
    if (tokens.size() == 3) {
        const std::string& op = tokens[1];
        if (isBoundName(tokens[0])) {
            // x op value
            const auto value = parseNumber(tokens[2]);
            if (!value) {
                return std::nullopt;
            }
            if (isLe(op)) {
                return BoundLine{tokens[0], std::nullopt, *value};
            }
            if (isGe(op)) {
                return BoundLine{tokens[0], *value, std::nullopt};
            }
            if (op == "=") {
                return BoundLine{tokens[0], *value, *value};
            }
            return std::nullopt;
        }
        // value op x
        const auto value = parseNumber(tokens[0]);
        if (!value || !isBoundName(tokens[2])) {
            return std::nullopt;
        }
        if (isLe(op)) {
            return BoundLine{tokens[2], *value, std::nullopt};
        }
        if (isGe(op)) {
            return BoundLine{tokens[2], std::nullopt, *value};
        }
        if (op == "=") {
            return BoundLine{tokens[2], *value, *value};
        }
        return std::nullopt;
    }
    if (tokens.size() == 5 && isLe(tokens[1]) && isLe(tokens[3]) && isBoundName(tokens[2])) {
        const auto lower = parseNumber(tokens[0]);
        const auto upper = parseNumber(tokens[4]);
        if (!lower || !upper) {
            return std::nullopt;
        }
        return BoundLine{tokens[2], *lower, *upper};
    }
    return std::nullopt;
}

}  // namespace

LpProblem readLp(const std::string& filename, ReadDiagnostics* diag) {
    if (diag != nullptr) {
        *diag = ReadDiagnostics{};
    }

    std::ifstream in(filename);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }

    LpProblem prob;
    std::unordered_map<std::string, Index> col_map;

    auto getOrCreateCol = [&](const std::string& name) -> Index {
        auto it = col_map.find(name);
        if (it != col_map.end()) {
            return it->second;
        }
        Index idx = prob.num_cols++;
        col_map[name] = idx;
        prob.col_names.push_back(name);
        prob.obj.push_back(0.0);
        prob.col_lower.push_back(0.0);
        prob.col_upper.push_back(kInf);
        prob.col_type.push_back(VarType::Continuous);
        return idx;
    };

    // Read all lines, without comments and blank ones. Each kept line carries its
    // 1-based line number in the file, for error messages.
    std::vector<std::pair<size_t, std::string>> lines;
    std::string line;
    size_t line_number = 0;
    while (std::getline(in, line)) {
        ++line_number;
        // Recorded on the raw line, before comments are stripped: this answers
        // "was there anything in the file", not "was there anything we
        // understood".
        if (diag != nullptr && !line.empty()) {
            diag->saw_content = true;
        }
        // Remove comments.
        auto bslash = line.find('\\');
        if (bslash != std::string::npos) {
            line.resize(bslash);
        }
        // Trim trailing whitespace.
        while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) {
            line.pop_back();
        }
        if (!line.empty()) {
            lines.emplace_back(line_number, std::move(line));
        }
    }

    LpSection section = LpSection::None;
    prob.sense = Sense::Minimize;

    std::vector<Triplet> triplets;

    const auto formatError = [&](size_t at_line, const std::string& what) {
        return ModelFormatError("Cannot read '" + filename + "' as CPLEX LP: line " +
                                std::to_string(at_line) + ": " + what);
    };

    // The objective and a constraint may both be broken over lines at any
    // token, so their tokens are collected here and parsed when they are whole.
    std::vector<std::string> objective;
    bool objective_started = false;
    OpenConstraint open;

    // Without this, a line that is no expression, or a constraint that lacks its
    // sense, would run into the terms of the line after it.
    const auto takeTerm = [&](std::vector<std::string>& terms, std::string& tok, size_t at_line) {
        if (lacksOperator(terms, tok)) {
            throw formatError(at_line, "no '+' or '-' between '" + terms.back() + "' and '" + tok +
                                           "' (they need spaces around them)");
        }
        if (isOutOfRange(tok)) {
            throw formatError(at_line, "the number '" + tok + "' is out of range");
        }
        if (tok.size() > 1 && (tok.front() == '+' || tok.front() == '-') && !isNumber(tok)) {
            throw formatError(at_line, "'" + tok + "' needs a space after its sign");
        }
        terms.push_back(std::move(tok));
    };

    const auto takeObjectiveToken = [&](std::string& tok, size_t at_line) {
        const bool first = !objective_started;
        objective_started = true;
        if (isLabel(tok)) {
            if (!first) {
                throw formatError(at_line, "the name '" + tok + "' is inside the objective");
            }
            return;
        }
        if (isSenseIndicator(tok) || isUnknownSense(tok)) {
            throw formatError(at_line, "'" + tok + "' is inside the objective");
        }
        takeTerm(objective, tok, at_line);
    };

    const auto finishObjective = [&] {
        const Expression expr = parseExpression(objective);
        for (const auto& [name, coeff] : expr.terms) {
            const Index idx = getOrCreateCol(name);
            prob.obj[idx] += coeff;
        }
        prob.obj_offset += expr.constant;
        objective.clear();
        objective_started = false;
    };

    const auto finishConstraint = [&](Real rhs) {
        const Index row = prob.num_rows++;
        prob.row_names.push_back(open.name.empty() ? "R" + std::to_string(row)
                                                   : std::move(open.name));
        const Expression expr = parseExpression(open.lhs);
        for (const auto& [name, coeff] : expr.terms) {
            const Index col = getOrCreateCol(name);
            triplets.push_back({row, col, coeff});
        }
        rhs -= expr.constant;
        prob.row_lower.push_back(isLessEqual(open.sense) ? -kInf : rhs);
        prob.row_upper.push_back(isGreaterEqual(open.sense) ? kInf : rhs);
        open = OpenConstraint{};
    };

    const auto takeConstraintToken = [&](std::string& tok, size_t at_line, bool starts_line) {
        if (open.line == 0) {
            // Another constraint may follow on the same line only if it is
            // named: anything else there is not part of what was read.
            if (!starts_line && !isLabel(tok)) {
                throw formatError(at_line,
                                  "'" + tok + "' follows the right-hand side of a constraint");
            }
            open.line = at_line;
            if (isLabel(tok)) {
                open.name = std::move(tok);
                open.name.pop_back();  // remove ':'
                return;
            }
        }
        const auto where = [&] {
            return " in the constraint that starts on line " + std::to_string(open.line);
        };
        if (open.sense.empty()) {
            if (isLabel(tok)) {
                throw formatError(
                    at_line,
                    "the name '" + tok + "' comes before a sense and right-hand side" + where());
            }
            if (isUnknownSense(tok)) {
                throw formatError(at_line,
                                  "'" + tok +
                                      "' is not a sense this reader knows (expected '<=', '>=' or "
                                      "'=', with spaces around it)" +
                                      where());
            }
            if (isSenseIndicator(tok)) {
                open.sense = std::move(tok);
            } else {
                takeTerm(open.lhs, tok, at_line);
            }
            return;
        }
        if (open.rhs_sign.empty() && (tok == "+" || tok == "-")) {
            open.rhs_sign = std::move(tok);
            return;
        }
        const auto rhs = parseNumber(tok);
        if (!rhs) {
            throw formatError(at_line,
                              "the right-hand side '" + tok + "' is not a number" + where());
        }
        finishConstraint(open.rhs_sign == "-" ? -*rhs : *rhs);
    };

    // Called wherever a section ends: at the next header or the end of the file.
    const auto finishSection = [&] {
        finishObjective();
        if (open.line != 0) {
            throw formatError(open.line,
                              "the constraint that starts here has no " +
                                  std::string(open.sense.empty() ? "sense and right-hand side"
                                                                 : "right-hand side") +
                                  " before its section ends");
        }
    };

    // A header may be indented, but no deeper than the first: a wrapped line can
    // hold just a column named like one ("end", "max").
    std::optional<size_t> header_indent;

    for (size_t li = 0; li < lines.size(); ++li) {
        const auto& [l_number, l] = lines[li];
        const size_t indent = l.find_first_not_of(" \t");

        // Check for section header.
        LpSection new_section = parseLpSection(l);
        // Nor can an END on the last line be a name where no name can stand (after
        // a whole constraint or among the bounds), or in a list of integer columns
        // when the model has no such column.
        const bool in_integer_list = section == LpSection::General || section == LpSection::Binary;
        const bool may_close = in_integer_list
                                   ? !col_map.contains(l.substr(indent))
                                   : section == LpSection::Bounds ||
                                         (section == LpSection::Constraints && open.line == 0);
        const bool closes_file =
            new_section == LpSection::End && li + 1 == lines.size() && may_close;
        if (new_section != LpSection::None &&
            (indent <= header_indent.value_or(indent) || closes_file)) {
            if (!header_indent) {
                header_indent = indent;
            }
            // Bounds is excluded: MPS spells a section BOUNDS as well, so an
            // MPS file fed to this reader would otherwise look like LP. So is an
            // indented MAX or MIN, which is what follows MPS's OBJSENSE.
            const bool also_mps = new_section == LpSection::Bounds ||
                                  (new_section == LpSection::Objective && indent > 0);
            if (diag != nullptr && !also_mps) {
                diag->saw_format_section = true;
            }
            finishSection();
            if (new_section == LpSection::Objective) {
                const std::string lower = toLower(l);
                if (lower.find("max") != std::string::npos) {
                    prob.sense = Sense::Maximize;
                } else {
                    prob.sense = Sense::Minimize;
                }
            }
            section = new_section;
            if (section == LpSection::End) {
                break;
            }
            continue;
        }

        // Tokenize.
        std::istringstream iss(l);
        std::vector<std::string> tokens;
        std::string tok;
        while (iss >> tok) {
            tokens.push_back(std::move(tok));
        }
        if (tokens.empty()) {
            continue;
        }

        // Skip a name (label: ) in the integrality sections.
        size_t start = 0;
        if (tokens.size() > 1 && tokens[0].back() == ':') {
            start = 1;
        }

        switch (section) {
            case LpSection::Objective: {
                for (std::string& t : tokens) {
                    takeObjectiveToken(t, l_number);
                }
                break;
            }

            case LpSection::Constraints: {
                for (size_t i = 0; i < tokens.size(); ++i) {
                    takeConstraintToken(tokens[i], l_number, i == 0);
                }
                break;
            }

            case LpSection::Bounds: {
                // Recognise the whole line before touching the model, so a
                // malformed line cannot leave a phantom column behind.
                const auto bound = parseBoundLine(tokens);
                if (!bound) {
                    throw ModelFormatError(
                        "Cannot read '" + filename + "' as CPLEX LP: line " +
                        std::to_string(l_number) +
                        " is not a recognised bound (expected "
                        "'x free', 'x <= u', 'x >= l', 'x = v', 'l <= x', 'u >= x', "
                        "'v = x' or 'l <= x <= u', or a section header this reader knows): " +
                        l);
                }
                const Index idx = getOrCreateCol(bound->name);
                if (bound->lower) {
                    prob.col_lower[idx] = *bound->lower;
                }
                if (bound->upper) {
                    prob.col_upper[idx] = *bound->upper;
                }
                break;
            }

            case LpSection::General: {
                for (size_t i = start; i < tokens.size(); ++i) {
                    Index idx = getOrCreateCol(tokens[i]);
                    prob.col_type[idx] = VarType::Integer;
                }
                break;
            }

            case LpSection::Binary: {
                for (size_t i = start; i < tokens.size(); ++i) {
                    Index idx = getOrCreateCol(tokens[i]);
                    prob.col_type[idx] = VarType::Binary;
                    prob.col_lower[idx] = 0.0;
                    prob.col_upper[idx] = 1.0;
                }
                break;
            }

            default:
                break;
        }
    }

    // The file may end without END; after END there is nothing left to finish.
    finishSection();

    prob.matrix = SparseMatrix(prob.num_rows, prob.num_cols, std::move(triplets));

    return prob;
}

}  // namespace mipx
