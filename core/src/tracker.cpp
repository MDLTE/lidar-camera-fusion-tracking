#include "lcf/tracker.hpp"

#include <algorithm>
#include <cmath>

#include "lcf/association.hpp"

namespace lcf {

GroundFilter::GroundFilter(const Eigen::Vector2d& position, const Eigen::Matrix2d& noise) {
  x_ << position, 0.0, 0.0;
  P_.setZero();
  P_.topLeftCorner<2, 2>() = noise;
  P_.bottomRightCorner<2, 2>() = Eigen::Matrix2d::Identity() * 100.0;  // Unknown velocity.
}

void GroundFilter::predict(double dt, double acceleration) {
  Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
  F(0, 2) = F(1, 3) = dt;
  Eigen::Matrix<double, 4, 2> G;
  G << Eigen::Matrix2d::Identity() * (0.5 * dt * dt), Eigen::Matrix2d::Identity() * dt;
  x_ = F * x_;
  P_ = F * P_ * F.transpose() + G * G.transpose() * acceleration * acceleration;
}

bool GroundFilter::update(const Eigen::Vector2d& position, const Eigen::Matrix2d& noise) {
  constexpr double kGate = 13.8;  // Chi-square, 2 degrees of freedom, 99.9 %.
  const Eigen::Vector2d innovation = position - x_.head<2>();
  const Eigen::Matrix2d S_inv = (P_.topLeftCorner<2, 2>() + noise).inverse();
  if (innovation.dot(S_inv * innovation) > kGate) return false;
  const Eigen::Matrix<double, 4, 2> K = P_.leftCols<2>() * S_inv;
  x_ += K * innovation;
  // Joseph form keeps the covariance symmetric and positive.
  Eigen::Matrix4d A = Eigen::Matrix4d::Identity();
  A.leftCols<2>() -= K;
  P_ = A * P_ * A.transpose() + K * noise * K.transpose();
  return true;
}

BoxFilter::BoxFilter(const cv::Rect2f& box) {
  const double z[] = {box.x + box.width / 2, box.y + box.height / 2, box.width, box.height};
  const double s = box.height;
  for (int i = 0; i < 4; ++i) {
    x_[i] = {z[i], 0.0};
    P_[i] = Eigen::Vector2d(std::pow(0.1 * s, 2), std::pow(0.1 * s, 2)).asDiagonal();
  }
}

// Nearby objects move more pixels per frame, so the noise follows the box height.
double BoxFilter::noiseScale() const { return std::max(10.0, x_[3](0)); }

void BoxFilter::predict() {
  Eigen::Matrix2d F;
  F << 1, 1, 0, 1;
  const double s = noiseScale();
  const Eigen::Matrix2d Q =
      Eigen::Vector2d(std::pow(0.05 * s, 2), std::pow(0.02 * s, 2)).asDiagonal();
  for (int i = 0; i < 4; ++i) {
    x_[i] = F * x_[i];
    P_[i] = F * P_[i] * F.transpose() + Q;
  }
}

void BoxFilter::update(const cv::Rect2f& box) {
  const double z[] = {box.x + box.width / 2, box.y + box.height / 2, box.width, box.height};
  const double r = std::pow(0.05 * noiseScale(), 2);
  for (int i = 0; i < 4; ++i) {
    const Eigen::Vector2d K = P_[i].col(0) / (P_[i](0, 0) + r);
    x_[i] += K * (z[i] - x_[i](0));
    Eigen::Matrix2d A = Eigen::Matrix2d::Identity();
    A.col(0) -= K;
    P_[i] = A * P_[i] * A.transpose() + K * r * K.transpose();
  }
}

cv::Rect2f BoxFilter::box() const {
  const double w = std::max(1.0, x_[2](0)), h = std::max(1.0, x_[3](0));
  return cv::Rect2f(static_cast<float>(x_[0](0) - w / 2), static_cast<float>(x_[1](0) - h / 2),
                    static_cast<float>(w), static_cast<float>(h));
}

ObjectClass Track::cls() const {
  return static_cast<ObjectClass>(std::max_element(votes.begin(), votes.end()) - votes.begin());
}

std::optional<Eigen::Vector3d> Track::position() const {
  if (!ground) return std::nullopt;
  return Eigen::Vector3d(ground->position().x(), ground->position().y(), ground_z);
}

double Tracker::cost(const Track& track, const Measurement& m) const {
  // A rider is sometimes seen as a pedestrian, but never as a car.
  const bool track_is_car = track.cls() == ObjectClass::kCar;
  if (track_is_car != (m.object->detection.cls == ObjectClass::kCar)) return kForbidden;

  const double overlap = iou(track.box_filter.box(), m.object->detection.box);
  if (!params_.associate_3d || !track.ground || !m.world) {
    return overlap > params_.min_iou ? 1.0 - overlap : kForbidden;
  }

  const double gate = params_.gate[static_cast<std::size_t>(track.cls())];
  const double distance = (m.world->head<2>() - track.ground->position()).norm();
  // Either cue is enough to propose a match: the image box fails when the camera
  // turns, and the LiDAR position when the points come from something else.
  if (overlap <= params_.min_iou && distance > gate) return kForbidden;
  return 0.5 * (1.0 - overlap) + 0.5 * std::min(1.0, distance / gate);
}

void Tracker::correct(Track& track, const Measurement& m) const {
  track.box_filter.update(m.object->detection.box);
  if (m.world) {
    if (!track.ground) {
      track.ground.emplace(m.world->head<2>(), m.noise);
    } else if (track.ground->update(m.world->head<2>(), m.noise)) {
      track.rejected = 0;
    } else if (++track.rejected >= 3) {
      // Three outliers in a row: the filter is the one that is wrong.
      track.ground.emplace(m.world->head<2>(), m.noise);
      track.history.clear();
      track.rejected = 0;
    }
    track.ground_z = m.world->z();
  }
  track.votes[static_cast<std::size_t>(m.object->detection.cls)] += m.object->detection.score;
  track.last = *m.object;
  track.missed = 0;
  ++track.hits;
  if (track.hits >= params_.min_hits) track.confirmed = true;
}

std::vector<Track> Tracker::update(const std::vector<FusedObject>& objects,
                                   const Eigen::Isometry3d& world_from_camera) {
  for (auto& t : tracks_) {
    t.box_filter.predict();
    if (t.ground) {
      t.ground->predict(params_.dt, params_.acceleration[static_cast<std::size_t>(t.cls())]);
    }
    ++t.missed;
  }

  std::vector<Measurement> measurements;
  for (const auto& object : objects) {
    Measurement m{&object, std::nullopt, Eigen::Matrix2d::Identity()};
    if (object.position) {
      m.world = world_from_camera * *object.position;
      // The depth of the center is much less certain than its direction.
      const Eigen::Vector2d ray =
          (m.world->head<2>() - world_from_camera.translation().head<2>()).normalized();
      const double range = object.position->norm();
      const double along = 0.5 + 0.01 * range, across = 0.15 + 0.005 * range;
      m.noise = across * across * Eigen::Matrix2d::Identity() +
                (along * along - across * across) * ray * ray.transpose();
    }
    measurements.push_back(m);
  }

  // Match confident detections first, then try the weak ones on what is left:
  // a weak detection next to a track is usually the same object, half hidden.
  std::vector<bool> used(measurements.size(), false), matched(tracks_.size(), false);
  for (const bool high : {true, false}) {
    std::vector<std::size_t> rows, cols;
    for (std::size_t t = 0; t < tracks_.size(); ++t) {
      if (!matched[t] && (high || tracks_[t].confirmed)) rows.push_back(t);
    }
    for (std::size_t d = 0; d < measurements.size(); ++d) {
      if ((objects[d].detection.score >= params_.high_score) == high) cols.push_back(d);
    }
    Eigen::MatrixXd costs(rows.size(), cols.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
      for (std::size_t c = 0; c < cols.size(); ++c) {
        costs(r, c) = cost(tracks_[rows[r]], measurements[cols[c]]);
      }
    }
    const auto assignment = assign(costs);
    for (std::size_t r = 0; r < rows.size(); ++r) {
      if (assignment[r] < 0) continue;
      const std::size_t d = cols[assignment[r]];
      correct(tracks_[rows[r]], measurements[d]);
      matched[rows[r]] = used[d] = true;
    }
  }

  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                               [&](const Track& t) {
                                 return t.missed > (t.confirmed ? params_.max_age : 1);
                               }),
                tracks_.end());

  for (std::size_t d = 0; d < measurements.size(); ++d) {
    if (used[d] || objects[d].detection.score < params_.birth_score) continue;
    Track t(next_id_++, objects[d].detection.box);
    correct(t, measurements[d]);
    tracks_.push_back(std::move(t));
  }

  std::vector<Track> visible;
  for (auto& t : tracks_) {
    if (t.missed > 0) continue;
    if (const auto p = t.position()) {
      t.history.push_back(*p);
      if (t.history.size() > 50) t.history.pop_front();
    }
    if (t.confirmed) visible.push_back(t);
  }
  return visible;
}

}  // namespace lcf
