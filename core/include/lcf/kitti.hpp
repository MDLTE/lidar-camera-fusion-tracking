#pragma once

#include <opencv2/core.hpp>
#include <ostream>
#include <string>
#include <vector>

#include "lcf/calibration.hpp"
#include "lcf/types.hpp"

namespace lcf {

/// One line of label_02/XXXX.txt.
struct Label {
  int frame = 0;
  int track_id = -1;
  std::string type;
  int truncated = 0;
  int occluded = 0;
  cv::Rect2f box;
  Eigen::Vector3d dimensions;  ///< Height, width, length [m].
  Eigen::Vector3d location;    ///< Center of the bottom face, rect frame [m].
  double rotation_y = 0.0;
};

/// Read a .bin sweep. A missing file throws std::runtime_error.
PointCloud loadPointCloud(const std::string& path);
std::vector<Label> loadLabels(const std::string& path);
/// Poses of the GPS/IMU in a local frame (x east, y north, z up) whose origin
/// is the first pose.
std::vector<Eigen::Isometry3d> loadPoses(const std::string& path);

/// Access to the files of one training sequence.
class KittiSequence {
 public:
  /// root is the folder that contains "training".
  KittiSequence(const std::string& root, const std::string& name);

  const std::string& name() const { return name_; }
  std::size_t size() const { return frames_; }
  const Calibration& calibration() const { return calib_; }
  const std::vector<Label>& labels() const { return labels_; }

  cv::Mat image(std::size_t frame) const;
  /// Empty when the dataset has no sweep for the frame (0001 lacks 177-180).
  PointCloud cloud(std::size_t frame) const;
  /// Pose of the rectified camera in the local world frame.
  const Eigen::Isometry3d& worldFromCamera(std::size_t frame) const {
    return world_from_camera_.at(frame);
  }

 private:
  std::string path(const std::string& folder, std::size_t frame, const char* ext) const;

  std::string base_;
  std::string name_;
  std::size_t frames_ = 0;
  Calibration calib_;
  std::vector<Label> labels_;
  std::vector<Eigen::Isometry3d> world_from_camera_;
};

}  // namespace lcf
