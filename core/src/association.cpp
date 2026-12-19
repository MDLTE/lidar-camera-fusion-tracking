#include "lcf/association.hpp"

#include <limits>

namespace lcf {

std::vector<int> assign(const Eigen::MatrixXd& cost) {
  const auto rows = static_cast<int>(cost.rows()), cols = static_cast<int>(cost.cols());
  if (rows == 0 || cols == 0) return std::vector<int>(static_cast<std::size_t>(rows), -1);
  if (rows > cols) {
    // The algorithm needs rows <= columns.
    const auto by_column = assign(cost.transpose());
    std::vector<int> result(static_cast<std::size_t>(rows), -1);
    for (int c = 0; c < cols; ++c) {
      if (by_column[c] >= 0) result[by_column[c]] = c;
    }
    return result;
  }

  // Shortest augmenting paths with potentials u, v. Index 0 is a sentinel.
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> u(rows + 1, 0.0), v(cols + 1, 0.0);
  std::vector<int> row_of(cols + 1, 0), previous(cols + 1, 0);
  for (int r = 1; r <= rows; ++r) {
    row_of[0] = r;
    int column = 0;
    std::vector<double> slack(cols + 1, kInf);
    std::vector<bool> visited(cols + 1, false);
    do {
      visited[column] = true;
      const int row = row_of[column];
      double delta = kInf;
      int next = 0;
      for (int c = 1; c <= cols; ++c) {
        if (visited[c]) continue;
        const double reduced = cost(row - 1, c - 1) - u[row] - v[c];
        if (reduced < slack[c]) {
          slack[c] = reduced;
          previous[c] = column;
        }
        if (slack[c] < delta) {
          delta = slack[c];
          next = c;
        }
      }
      for (int c = 0; c <= cols; ++c) {
        if (visited[c]) {
          u[row_of[c]] += delta;
          v[c] -= delta;
        } else {
          slack[c] -= delta;
        }
      }
      column = next;
    } while (row_of[column] != 0);
    while (column != 0) {
      row_of[column] = row_of[previous[column]];
      column = previous[column];
    }
  }

  std::vector<int> result(static_cast<std::size_t>(rows), -1);
  for (int c = 1; c <= cols; ++c) {
    if (row_of[c] > 0 && cost(row_of[c] - 1, c - 1) < kForbidden) result[row_of[c] - 1] = c - 1;
  }
  return result;
}

}  // namespace lcf
