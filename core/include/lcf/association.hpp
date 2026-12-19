#pragma once

#include <Eigen/Core>
#include <vector>

namespace lcf {

/// Cost of a pair that must not be matched.
constexpr double kForbidden = 1e6;

/// Minimum-cost assignment (Hungarian algorithm, O(n^3)) of rows to columns.
/// Returns the column of each row, or -1. Forbidden pairs are never returned.
std::vector<int> assign(const Eigen::MatrixXd& cost);

}  // namespace lcf
