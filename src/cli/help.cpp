#include "help.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace mipx::cli {

namespace {

constexpr std::size_t kTextColumn = 42;
constexpr std::size_t kLineWidth = 100;

/// Print `left`, then `text` from kTextColumn on, wrapped at kLineWidth.
void printEntry(std::FILE* out, const std::string& left, std::string_view text) {
    std::string line = "  " + left;
    if (line.size() + 2 > kTextColumn) {
        std::fprintf(out, "%s\n", line.c_str());
        line.clear();
    }
    line.resize(kTextColumn, ' ');
    bool first = true;
    while (!text.empty()) {
        const std::size_t space = text.find(' ');
        const std::string_view word = text.substr(0, space);
        text = space == std::string_view::npos ? std::string_view{} : text.substr(space + 1);
        if (!first && line.size() + 1 + word.size() > kLineWidth) {
            std::fprintf(out, "%s\n", line.c_str());
            line.assign(kTextColumn, ' ');
            first = true;
        }
        if (!first) {
            line += ' ';
        }
        line += word;
        first = false;
    }
    std::fprintf(out, "%s\n", line.c_str());
}

/// The kPresolveRules whose setting in `options` differs from an LP's default
/// under the dual simplex, each as "<flag> on|off", comma-separated; "none"
/// when none does.
std::string presolveDifferences(const PresolveOptions& options) {
    const PresolveOptions dual_defaults = PresolveOptions::dualSimplex();
    std::string out;
    for (const PresolveRule& rule : kPresolveRules) {
        if (options.*rule.option != dual_defaults.*rule.option) {
            out += (out.empty() ? "" : ", ") + std::string(rule.flag) + " " +
                   showValue(options.*rule.option);
        }
    }
    return out.empty() ? "none" : out;
}

}  // namespace

void printHelp(std::FILE* out, const CliOptions& options) {
    std::fprintf(
        out,
        "Usage: mipx-solve <model-file> [options]\n"
        "\n"
        "Solve the LP or MIP in an MPS or LP file. --[no-]x stands for --x and --no-x; the "
        "last one\n"
        "given wins.\n");
    for (const OptionGroup* group : options.groups) {
        std::fprintf(out, "\n%s:\n", group->title().c_str());
        for (const OptionBase* option : group->entries()) {
            const std::string& names = option->doc().names;
            std::string text = option->doc().text;
            if (!option->defaultText().empty()) {
                text += " (default " + option->defaultText() + ")";
            }
            printEntry(out,
                       option->placeholder().empty() ? names : names + " " + option->placeholder(),
                       text);
        }
    }
    std::fprintf(out,
                 "\n"
                 "The presolve defaults of an LP are those under --dual. Under --barrier on the "
                 "CPU: %s.\n"
                 "Under --pdlp, --concurrent-root or a --barrier that may use the GPU: %s.\n",
                 presolveDifferences(presolveDefaults(false, LpMode::Barrier)).c_str(),
                 presolveDifferences(presolveDefaults(false, LpMode::Pdlp)).c_str());
}

}  // namespace mipx::cli
