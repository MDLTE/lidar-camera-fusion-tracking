#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <random>

#include "lcf/association.hpp"

TEST(Assign, BeatsGreedy) {
  Eigen::MatrixXd cost(2, 2);
  cost << 1.0, 2.0, 1.1, 10.0;  // Greedy takes (0, 0) and ends up paying 11.
  EXPECT_EQ(lcf::assign(cost), (std::vector<int>{1, 0}));
}

TEST(Assign, HandlesEmptyAndForbidden) {
  EXPECT_TRUE(lcf::assign(Eigen::MatrixXd(0, 3)).empty());
  EXPECT_EQ(lcf::assign(Eigen::MatrixXd(2, 0)), (std::vector<int>{-1, -1}));
  Eigen::MatrixXd cost(2, 2);
  cost << lcf::kForbidden, 0.5, lcf::kForbidden, 0.1;
  EXPECT_EQ(lcf::assign(cost), (std::vector<int>{-1, 1}));
}

TEST(Assign, MatchesBruteForce) {
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> value(0.0, 1.0);
  for (int trial = 0; trial < 200; ++trial) {
    const int rows = 1 + trial % 5, cols = 1 + (trial / 5) % 6;
    const Eigen::MatrixXd cost =
        Eigen::MatrixXd::NullaryExpr(rows, cols, [&]() { return value(rng); });
    const auto result = lcf::assign(cost);
    double total = 0.0;
    int matches = 0;
    for (int r = 0; r < rows; ++r) {
      if (result[r] >= 0) total += cost(r, result[r]), ++matches;
    }
    ASSERT_EQ(matches, std::min(rows, cols));

    const Eigen::MatrixXd wide = rows <= cols ? cost : Eigen::MatrixXd(cost.transpose());
    std::vector<int> order(static_cast<std::size_t>(wide.cols()));
    std::iota(order.begin(), order.end(), 0);
    double best = 1e9;
    do {
      double sum = 0.0;
      for (int r = 0; r < wide.rows(); ++r) sum += wide(r, order[r]);
      best = std::min(best, sum);
    } while (std::next_permutation(order.begin(), order.end()));
    EXPECT_NEAR(total, best, 1e-9);
  }
}
