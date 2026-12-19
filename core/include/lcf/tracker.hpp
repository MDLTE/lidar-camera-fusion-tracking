#pragma once

#include <Eigen/Geometry>
#include <array>
#include <deque>
#include <optional>
#include <vector>

#include "lcf/types.hpp"

namespace lcf {

struct TrackerParams {
  double dt = 0.1;             ///< KITTI runs at 10 Hz.
  float high_score = 0.5F;     ///< Detections matched first.
  float birth_score = 0.6F;    ///< Minimum score to start a track.
  int min_hits = 2;            ///< Matches needed to report a track.
  int max_age = 12;            ///< Frames a confirmed track survives unmatched.
  float min_iou = 0.35F;       ///< Gate for the predicted image box.
  bool associate_3d = true;  ///< False: match by image box only (ablation study).
  std::array<double, 3> gate{3.0, 1.2, 2.0};          ///< Bird's-eye gate per class [m].
  std::array<double, 3> acceleration{3.0, 1.0, 2.0};  ///< Process noise per class [m/s^2].
};

/// Constant-velocity Kalman filter on the ground plane: x, y, vx, vy.
class GroundFilter {
 public:
  GroundFilter(const Eigen::Vector2d& position, const Eigen::Matrix2d& noise);
  void predict(double dt, double acceleration);
  /// Returns false, without using the measurement, if it is an outlier.
  bool update(const Eigen::Vector2d& position, const Eigen::Matrix2d& noise);
  Eigen::Vector2d position() const { return x_.head<2>(); }
  Eigen::Vector2d velocity() const { return x_.tail<2>(); }
  const Eigen::Matrix4d& covariance() const { return P_; }

 private:
  Eigen::Vector4d x_;
  Eigen::Matrix4d P_;
};

/// Constant-velocity filter for the image box (cx, cy, w, h), each coordinate apart.
class BoxFilter {
 public:
  explicit BoxFilter(const cv::Rect2f& box);
  void predict();
  void update(const cv::Rect2f& box);
  cv::Rect2f box() const;

 private:
  double noiseScale() const;
  std::array<Eigen::Vector2d, 4> x_;
  std::array<Eigen::Matrix2d, 4> P_;
};

struct Track {
  Track(int track_id, const cv::Rect2f& box) : id(track_id), box_filter(box) {}

  int id = 0;
  BoxFilter box_filter;
  std::optional<GroundFilter> ground;  ///< Missing until the LiDAR sees the object.
  double ground_z = 0.0;               ///< Height of the ground in the world frame.
  int rejected = 0;                    ///< LiDAR outliers in a row.
  int hits = 0;
  int missed = 0;
  bool confirmed = false;
  std::array<float, 3> votes{};  ///< Accumulated score per class.
  FusedObject last;              ///< Last matched object.
  std::deque<Eigen::Vector3d> history;  ///< World positions, oldest first.

  ObjectClass cls() const;
  /// Filtered position in the world frame.
  std::optional<Eigen::Vector3d> position() const;
};

/// Tracks objects in a fixed world frame, so that the motion of the car that
/// carries the sensors does not look like motion of the objects.
class Tracker {
 public:
  explicit Tracker(const TrackerParams& params = {}) : params_(params) {}

  /// Process one frame and return the confirmed tracks that were matched in it.
  std::vector<Track> update(const std::vector<FusedObject>& objects,
                            const Eigen::Isometry3d& world_from_camera);

 private:
  struct Measurement {
    const FusedObject* object;
    std::optional<Eigen::Vector3d> world;
    Eigen::Matrix2d noise;
  };
  double cost(const Track& track, const Measurement& m) const;
  void correct(Track& track, const Measurement& m) const;

  TrackerParams params_;
  std::vector<Track> tracks_;
  int next_id_ = 1;
};

}  // namespace lcf
