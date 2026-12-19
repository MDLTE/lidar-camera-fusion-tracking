#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "lcf/calibration.hpp"
#include "lcf/types.hpp"

namespace lcf {

/// A LiDAR point that falls inside the image.
struct ProjectedPoint {
  cv::Point2f pixel;
  Eigen::Vector3f rect;  ///< Position in the rectified camera frame [m].
  int index = 0;         ///< Column in the original sweep.
};

/// Project a sweep onto the image, dropping the points that are behind the
/// camera, closer than min_depth or outside the image.
std::vector<ProjectedPoint> projectCloud(const PointCloud& cloud, const Calibration& calib,
                                         const cv::Size& image_size, float min_depth = 1.0F);

}  // namespace lcf
