#pragma once

#include <array>
#include <vector>

#include "lcf/calibration.hpp"
#include "lcf/projection.hpp"
#include "lcf/types.hpp"

namespace lcf {

/// Plane in the rect frame with a unit normal that points up.
struct GroundPlane {
  // Flat road at the height of the KITTI camera (1.65 m).
  Eigen::Vector3f normal{0.F, -1.F, 0.F};
  float offset = 1.65F;

  float height(const Eigen::Vector3f& p) const { return normal.dot(p) + offset; }
  /// y coordinate of the ground under (x, z).
  float yAt(float x, float z) const {
    return -(normal.x() * x + normal.z() * z + offset) / normal.y();
  }
};

/// RANSAC road plane. Returns the flat default if there is not enough support.
GroundPlane estimateGround(const std::vector<ProjectedPoint>& points);

struct FusionParams {
  float ground_clearance = 0.25F;  ///< Points below this height are road [m].
  float max_height = 3.0F;
  float depth_gap = 0.8F;  ///< Empty depth that separates two clusters [m].
  int min_points = 3;
  /// Distance from the visible surface to the center of people and bicycles [m].
  float pedestrian_offset = 0.1F;
  float cyclist_offset = 0.3F;
  /// Size of an average car, to find its center from the side that is visible [m].
  float car_length = 4.2F;
  float car_width = 1.7F;
};

/// Find the 3D position of each detection from the LiDAR points in its box.
std::vector<FusedObject> fuse(const std::vector<Detection>& detections,
                              const std::vector<ProjectedPoint>& points,
                              const GroundPlane& ground, const Calibration& calib,
                              const cv::Size& image_size, const FusionParams& params = {});

}  // namespace lcf
