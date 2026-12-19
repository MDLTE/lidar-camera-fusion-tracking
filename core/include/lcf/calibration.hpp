#pragma once

#include <Eigen/Geometry>
#include <string>

namespace lcf {

/// Calibration of one KITTI tracking sequence.
///
/// "rect" is the rectified camera 0 frame (x right, y down, z forward), where
/// KITTI gives its 3D labels. The LiDAR frame is x forward, y left, z up.
struct Calibration {
  Eigen::Matrix<double, 3, 4> P2 = Eigen::Matrix<double, 3, 4>::Zero();
  Eigen::Isometry3d rect_from_velo = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d velo_from_imu = Eigen::Isometry3d::Identity();

  /// Read calib/XXXX.txt. Throws std::runtime_error if a matrix is missing.
  static Calibration load(const std::string& path);

  /// Pixel (u, v) and depth of a point in the rect frame. The pixel is only
  /// meaningful when the depth is positive.
  Eigen::Vector3d project(const Eigen::Vector3d& point_rect) const;
};

}  // namespace lcf
