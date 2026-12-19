#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "lcf/kitti.hpp"
#include "lcf/projection.hpp"

namespace {

class KittiFiles : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::temp_directory_path() / (std::string("lcf_") + info->name());
    std::filesystem::create_directories(dir_);
  }
  void TearDown() override { std::filesystem::remove_all(dir_); }
  std::string write(const std::string& name, const std::string& text) {
    const auto path = (dir_ / name).string();
    std::ofstream(path, std::ios::binary) << text;
    return path;
  }
  std::filesystem::path dir_;
};

// Ideal sensors at the same place: only the axes change. As in the real files,
// some keys have a colon and some do not.
const char* kCalib =
    "P2: 700 0 600 0 0 700 180 0 0 0 1 0\n"
    "R_rect 1 0 0 0 1 0 0 0 1\n"
    "Tr_velo_cam 0 -1 0 0 0 0 -1 0 1 0 0 0\n"
    "Tr_imu_velo 1 0 0 -0.8 0 1 0 0.3 0 0 1 -0.8\n";

}  // namespace

TEST_F(KittiFiles, CalibrationProjectsAKnownPoint) {
  const auto calib = lcf::Calibration::load(write("calib.txt", kCalib));
  // 20 m ahead, 2 m to the left and 1 m below the sensor.
  const Eigen::Vector3d rect = calib.rect_from_velo * Eigen::Vector3d(20, 2, -1);
  EXPECT_TRUE(rect.isApprox(Eigen::Vector3d(-2, 1, 20)));
  EXPECT_TRUE(calib.project(rect).isApprox(Eigen::Vector3d(530, 215, 20)));
}

TEST_F(KittiFiles, CalibrationRejectsMissingMatrix) {
  EXPECT_THROW(lcf::Calibration::load(write("calib.txt", "P2: 1 2 3\n")), std::runtime_error);
  EXPECT_THROW(lcf::Calibration::load("/nonexistent"), std::runtime_error);
}

TEST_F(KittiFiles, ProjectionDropsPointsOutsideTheImage) {
  const auto calib = lcf::Calibration::load(write("calib.txt", kCalib));
  lcf::PointCloud cloud(4, 3);
  cloud.col(0) << 20, 2, -1, 0;   // Visible.
  cloud.col(1) << -20, 2, -1, 0;  // Behind the camera.
  cloud.col(2) << 5, 50, 0, 0;    // Far to the left.
  const auto points = lcf::projectCloud(cloud, calib, {1242, 375});
  ASSERT_EQ(points.size(), 1U);
  EXPECT_EQ(points[0].index, 0);
  EXPECT_NEAR(points[0].pixel.x, 530.F, 1e-3);
}

TEST_F(KittiFiles, PointCloudSizeComesFromTheFile) {
  const float values[8] = {1, 2, 3, 0.5F, 4, 5, 6, 0.1F};
  const std::string bytes(reinterpret_cast<const char*>(values), sizeof(values));
  const auto cloud = lcf::loadPointCloud(write("a.bin", bytes));
  ASSERT_EQ(cloud.cols(), 2);
  EXPECT_FLOAT_EQ(cloud(2, 1), 6.F);
  EXPECT_THROW(lcf::loadPointCloud(write("b.bin", bytes.substr(0, 30))), std::runtime_error);
}

TEST_F(KittiFiles, ReadsLabels) {
  const auto labels = lcf::loadLabels(
      write("l.txt", "3 7 Car 0 1 -1.7 296.7 161.7 455.2 292.3 2.0 1.8 4.4 -4.5 1.8 13.4 -2.1\n"));
  ASSERT_EQ(labels.size(), 1U);
  EXPECT_EQ(labels[0].frame, 3);
  EXPECT_EQ(labels[0].track_id, 7);
  EXPECT_NEAR(labels[0].box.width, 158.5, 1e-3);
  EXPECT_DOUBLE_EQ(labels[0].location.z(), 13.4);
}

TEST_F(KittiFiles, PosesStartAtTheOriginAndMeasureMeters) {
  // 1e-5 degrees of latitude are 1.11 m to the north.
  const auto poses = lcf::loadPoses(write("o.txt", "49.0 8.4 110 0 0 0\n49.00001 8.4 110 0 0 0\n"));
  ASSERT_EQ(poses.size(), 2U);
  EXPECT_TRUE(poses[0].translation().isZero());
  EXPECT_NEAR(poses[1].translation().y(), 1.113, 0.01);
  EXPECT_NEAR(poses[1].translation().x(), 0.0, 1e-6);
}
