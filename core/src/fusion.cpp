#include "lcf/fusion.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <random>

namespace lcf {

const char* toString(ObjectClass c) {
  switch (c) {
    case ObjectClass::kCar: return "Car";
    case ObjectClass::kPedestrian: return "Pedestrian";
    case ObjectClass::kCyclist: return "Cyclist";
  }
  return "Misc";
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float shared = (a & b).area();
  const float total = a.area() + b.area() - shared;
  return total > 0.F ? shared / total : 0.F;
}

GroundPlane estimateGround(const std::vector<ProjectedPoint>& points) {
  constexpr float kInlier = 0.12F;
  constexpr int kIterations = 150;
  const GroundPlane flat;

  std::vector<Eigen::Vector3f> candidates;
  for (const auto& p : points) {
    if (p.rect.z() < 40.F && std::abs(flat.height(p.rect)) < 0.8F) candidates.push_back(p.rect);
  }
  if (candidates.size() < 100) return flat;

  std::mt19937 rng(0);  // Fixed seed: the same frame always gives the same plane.
  std::uniform_int_distribution<std::size_t> pick(0, candidates.size() - 1);
  GroundPlane best = flat;
  std::size_t best_inliers = 0;
  const auto countInliers = [&](const GroundPlane& g) {
    return static_cast<std::size_t>(
        std::count_if(candidates.begin(), candidates.end(),
                      [&](const auto& p) { return std::abs(g.height(p)) < kInlier; }));
  };
  for (int i = 0; i < kIterations; ++i) {
    const auto &a = candidates[pick(rng)], &b = candidates[pick(rng)], &c = candidates[pick(rng)];
    Eigen::Vector3f n = (b - a).cross(c - a);
    if (n.norm() < 1e-3F) continue;
    n.normalize();
    if (n.y() > 0.F) n = -n;
    if (n.y() > -0.985F) continue;  // More than 10 degrees of slope: not the road.
    const GroundPlane g{n, -n.dot(a)};
    const std::size_t inliers = countInliers(g);
    if (inliers > best_inliers) {
      best_inliers = inliers;
      best = g;
    }
  }
  if (best_inliers < 100) return flat;

  // Least-squares refinement on the inliers.
  Eigen::Vector3f mean = Eigen::Vector3f::Zero();
  for (const auto& p : candidates) {
    if (std::abs(best.height(p)) < kInlier) mean += p;
  }
  mean /= static_cast<float>(best_inliers);
  Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
  for (const auto& p : candidates) {
    if (std::abs(best.height(p)) < kInlier) cov += (p - mean) * (p - mean).transpose();
  }
  Eigen::Vector3f n = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f>(cov).eigenvectors().col(0);
  if (n.y() > 0.F) n = -n;
  if (n.y() > -0.985F) return best;
  return {n, -n.dot(mean)};
}

namespace {

// Average height of each class, to guess the depth from the size of the box [m].
constexpr std::array<float, 3> kClassHeight{1.5F, 1.75F, 1.75F};

// Depth of the center of a car. Seen from behind, a car is narrow and its center
// is half a length away; seen from the side, it is wide and the center is closer.
// The points must be sorted by depth.
float carCenterDepth(const std::vector<const ProjectedPoint*>& points, const cv::Rect2f& box,
                     bool cut, float fx, const FusionParams& params) {
  const std::size_t n = points.size();
  const float near = points[n / 10]->rect.z();
  float width = box.width * near / fx;
  if (cut) {
    // The box does not show the whole car: use the width of the points.
    std::vector<float> xs;
    for (const auto* p : points) xs.push_back(p->rect.x());
    std::sort(xs.begin(), xs.end());
    width = xs[n * 95 / 100] - xs[n * 5 / 100];
  }
  const float extent = std::clamp(params.car_length + params.car_width - width,
                                  params.car_width, params.car_length);
  return near + extent / 2;
}

}  // namespace

std::vector<FusedObject> fuse(const std::vector<Detection>& detections,
                              const std::vector<ProjectedPoint>& points,
                              const GroundPlane& ground, const Calibration& calib,
                              const cv::Size& image_size, const FusionParams& params) {
  std::vector<ProjectedPoint> obstacles;
  for (const auto& p : points) {
    const float height = ground.height(p.rect);
    if (height > params.ground_clearance && height < params.max_height) obstacles.push_back(p);
  }

  const auto fx = static_cast<float>(calib.P2(0, 0));
  std::vector<FusedObject> objects;
  objects.reserve(detections.size());
  for (const auto& detection : detections) {
    FusedObject object;
    object.detection = detection;
    const cv::Rect2f& box = detection.box;
    const auto cls = static_cast<std::size_t>(detection.cls);

    // The border of the box is mostly background, so shrink it.
    const float mx = box.width * (detection.cls == ObjectClass::kCar ? 0.1F : 0.2F);
    const float my = box.height * 0.1F;
    const cv::Rect2f core(box.x + mx, box.y + my, box.width - 2 * mx, box.height - 2 * my);
    std::vector<const ProjectedPoint*> inside;
    for (const auto& p : obstacles) {
      if (core.contains(p.pixel)) inside.push_back(&p);
    }
    std::sort(inside.begin(), inside.end(),
              [](const auto* a, const auto* b) { return a->rect.z() < b->rect.z(); });

    // A box cut by the image border says nothing about the size of the object.
    const bool cut = box.x < 2.F || box.y < 2.F ||
                     box.x + box.width > static_cast<float>(image_size.width) - 2.F ||
                     box.y + box.height > static_cast<float>(image_size.height) - 2.F;
    const float expected_depth = fx * kClassHeight[cls] / box.height;
    const cv::Point2f center(box.x + box.width / 2, box.y + box.height / 2);

    // Split by gaps in depth. The object is the cluster that covers most of the
    // box, giving more weight to the middle and to a depth that fits its size.
    std::size_t best_begin = 0, best_end = 0;
    float best_score = 0.F;
    for (std::size_t begin = 0; begin < inside.size();) {
      std::size_t end = begin + 1;
      while (end < inside.size() &&
             inside[end]->rect.z() - inside[end - 1]->rect.z() < params.depth_gap) {
        ++end;
      }
      float score = 0.F;
      for (std::size_t i = begin; i < end; ++i) {
        const float du = (inside[i]->pixel.x - center.x) / (0.5F * box.width);
        const float dv = (inside[i]->pixel.y - center.y) / (0.5F * box.height);
        score += std::exp(-(du * du + dv * dv));
      }
      const float depth = inside[(begin + end) / 2]->rect.z();
      if (!cut) {
        const float ratio = std::log(depth / expected_depth) / 0.35F;
        score *= std::exp(-0.5F * ratio * ratio);
      }
      if (end - begin >= static_cast<std::size_t>(params.min_points) && score > best_score) {
        best_score = score;
        best_begin = begin;
        best_end = end;
      }
      begin = end;
    }

    if (best_end > best_begin) {
      for (std::size_t i = best_begin; i < best_end; ++i) object.points.push_back(inside[i]->index);
      // The LiDAR only sees the near surface: push the center back.
      float depth = 0.F;
      if (detection.cls == ObjectClass::kCar) {
        depth = carCenterDepth({inside.begin() + best_begin, inside.begin() + best_end}, box, cut,
                               fx, params);
      } else {
        depth = inside[(best_begin + best_end) / 2]->rect.z() +
                (detection.cls == ObjectClass::kPedestrian ? params.pedestrian_offset
                                                           : params.cyclist_offset);
      }
      // Sideways, the middle of the box is a better center than the points. When
      // the box is cut it is not, so use the points instead.
      const auto cx = static_cast<float>(calib.P2(0, 2));
      const auto tx = static_cast<float>(calib.P2(0, 3));
      float u = center.x;
      if (cut) {
        std::vector<float> us;
        for (std::size_t i = best_begin; i < best_end; ++i) us.push_back(inside[i]->pixel.x);
        std::nth_element(us.begin(), us.begin() + us.size() / 2, us.end());
        u = us[us.size() / 2];
      }
      const float x = ((u - cx) * depth - tx) / fx;
      object.position = Eigen::Vector3d(x, ground.yAt(x, depth), depth);
    }
    objects.push_back(std::move(object));
  }
  return objects;
}

}  // namespace lcf
