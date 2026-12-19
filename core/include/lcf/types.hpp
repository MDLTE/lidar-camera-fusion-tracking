#pragma once

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace lcf {

/// One LiDAR sweep, a column per point: x, y, z [m] and reflectance.
using PointCloud = Eigen::Matrix<float, 4, Eigen::Dynamic>;

enum class ObjectClass { kCar, kPedestrian, kCyclist };
const char* toString(ObjectClass c);

/// 2D detection in pixel coordinates of the left color image.
struct Detection {
  cv::Rect2f box;
  float score = 0.F;
  ObjectClass cls = ObjectClass::kCar;
};

/// Detection plus the 3D position recovered from the LiDAR, if there was one.
struct FusedObject {
  Detection detection;
  /// Estimated object center on the ground, in the rectified camera frame [m].
  std::optional<Eigen::Vector3d> position;
  /// LiDAR points that support the position (indices into the sweep).
  std::vector<int> points;
};

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

}  // namespace lcf
