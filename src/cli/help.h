#pragma once

/// @file help.h
/// `mipx-solve --help`, made from the table of options.

#include "options.h"

#include <cstdio>

namespace mipx::cli {

/// `options` are the defaults it shows, so none may have been parsed.
void printHelp(std::FILE* out, const CliOptions& options);

}  // namespace mipx::cli
