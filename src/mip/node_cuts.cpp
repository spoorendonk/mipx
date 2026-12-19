#include "node_cuts.h"

#include "mipx/dual_simplex.h"

namespace mipx {

namespace {

constexpr Int kMaxCutsPerRound = 1000;
constexpr double kWorkUnitsPerTick = 1e-6;
// The separation's work: some for free, as the first nodes' cuts are worth the
// most, then a share of the node LPs'. On roll3000 it would pass theirs.
constexpr double kFreeWork = 1000.0;
constexpr double kLpWorkShare = 0.2;

/// The path family, and the tableau family if asked for, with the root's
/// choice of cut generation.
CutFamilyConfig nodeFamilies(const CutFamilyConfig& root, bool tableau) {
    CutFamilyConfig config;
    config.gomory = false;
    config.mir = false;
    config.cover = false;
    config.implied_bound = false;
    config.clique = false;
    config.zero_half = false;
    config.mixing = false;
    config.cmir = false;
    config.strong_cg = false;
    config.lifted_cover = false;
    config.mod_k = false;
    config.intersection_cut = false;
    config.multi_row = false;
    config.flow_cover = false;
    config.aggregate = false;
    config.tableau = tableau;
    config.path = true;
    config.cut_generation_covers = root.cut_generation_covers;
    return config;
}

}  // namespace

NodeCutSeparator::NodeCutSeparator(const LpProblem& model, const VariableBoundStore& bounds,
                                   bool row_bounds, const CutFamilyConfig& config, bool tableau,
                                   bool strengthen, const Deadline& deadline)
    : model_(model), bounds_(bounds), row_limit_(model.num_rows) {
    if (row_bounds) {
        if (bounds_.numVUBs() == 0 && bounds_.numVLBs() == 0) {
            bounds_.init(model_.num_cols);
        }
        setup_work_ =
            static_cast<double>(bounds_.addFromRows(model_, deadline)) * kWorkUnitsPerTick;
    }
    if (bounds_.numVUBs() > 0 || bounds_.numVLBs() > 0) {
        separators_.setVariableBoundStore(&bounds_);
    }
    separators_.setConfig(nodeFamilies(config, tableau));
    separators_.setMaxCutsPerFamily(kMaxCutsPerRound);
    separators_.setStrengthenCuts(strengthen);
    separators_.setDeadline(deadline);
}

std::vector<Cut> NodeCutSeparator::separate(DualSimplexSolver& lp, std::span<const Real> primals,
                                            double& work) {
    separators_.setGlobalRowCount(lp.numRows());
    separators_.setTableauLpIterations(lp_iterations_);
    CutPool pool;
    pool.rejectDuplicatesOnly();
    CutSeparationStats stats;
    separators_.separate(lp, model_, primals, pool, stats);
    const double spent = static_cast<double>(stats.work()) * kWorkUnitsPerTick;
    work_ += spent;
    work += spent;

    std::vector<Cut> cuts;
    cuts.reserve(static_cast<std::size_t>(pool.size()));
    for (Index i = 0; i < pool.size(); ++i) {
        // Never promoted: a cut that the separator calls local is dropped (#219).
        if (pool[i].isUnconditionalGlobal()) {
            cuts.push_back(pool[i]);
        }
    }
    return cuts;
}

bool NodeCutSeparator::withinWorkBudget() const {
    return work_ <= kFreeWork + kLpWorkShare * lp_work_;
}

}  // namespace mipx
