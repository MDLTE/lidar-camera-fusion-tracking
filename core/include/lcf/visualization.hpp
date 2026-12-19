#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "lcf/fusion.hpp"
#include "lcf/projection.hpp"
#include "lcf/tracker.hpp"

namespace lcf {

/// Distinct, repeatable color (BGR) for a track ID.
cv::Scalar trackColor(int id);

/// Draw LiDAR points colored by distance: red is near, blue is far.
void drawPoints(cv::Mat& image, const std::vector<ProjectedPoint>& points,
                float max_distance = 60.F, int radius = 1);

/// Draw box, class, ID and distance of each track.
void drawTracks(cv::Mat& image, const std::vector<Track>& tracks,
                const Eigen::Isometry3d& world_from_camera);

/// Bird's-eye view with the car on the left edge, looking right.
cv::Mat drawBirdsEye(const std::vector<ProjectedPoint>& points, const GroundPlane& ground,
                     const std::vector<Track>& tracks,
                     const Eigen::Isometry3d& world_from_camera, int width);

}  // namespace lcf
