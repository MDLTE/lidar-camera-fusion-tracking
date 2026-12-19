#include "lcf/visualization.hpp"

#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>

namespace lcf {
namespace {

void drawLabel(cv::Mat& image, const std::string& text, cv::Point corner,
               const cv::Scalar& color) {
  constexpr double kScale = 0.45;
  int baseline = 0;
  const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, kScale, 1, &baseline);
  corner.x = std::max(0, std::min(corner.x, image.cols - size.width - 4));
  corner.y = std::max(size.height + 6, corner.y);
  cv::rectangle(image, {corner.x, corner.y - size.height - 6},
                {corner.x + size.width + 4, corner.y}, color, cv::FILLED);
  cv::putText(image, text, {corner.x + 2, corner.y - 4}, cv::FONT_HERSHEY_SIMPLEX, kScale,
              cv::Scalar::all(0), 1, cv::LINE_AA);
}

}  // namespace

cv::Scalar trackColor(int id) {
  // The golden angle spreads consecutive IDs around the hue circle.
  const auto hue = static_cast<uchar>(std::fmod(id * 137.508, 360.0) / 2.0);
  cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 170, 255)), bgr;
  cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
  return bgr.at<cv::Vec3b>(0, 0);
}

void drawPoints(cv::Mat& image, const std::vector<ProjectedPoint>& points, float max_distance,
                int radius) {
  cv::Mat ramp(1, 256, CV_8U), colors;
  for (int i = 0; i < 256; ++i) ramp.at<uchar>(i) = static_cast<uchar>(255 - i);
  cv::applyColorMap(ramp, colors, cv::COLORMAP_TURBO);
  for (const auto& p : points) {
    const float distance = std::min(p.rect.norm() / max_distance, 1.F);
    const auto color = colors.at<cv::Vec3b>(static_cast<int>(distance * 255.F));
    cv::circle(image, p.pixel, radius, cv::Scalar(color), cv::FILLED);
  }
}

void drawTracks(cv::Mat& image, const std::vector<Track>& tracks,
                const Eigen::Isometry3d& world_from_camera) {
  const Eigen::Isometry3d camera_from_world = world_from_camera.inverse();
  for (const auto& track : tracks) {
    const cv::Scalar color = trackColor(track.id);
    cv::rectangle(image, track.last.detection.box, color, 2);
    char text[64];
    if (const auto world = track.position()) {
      const Eigen::Vector3d p = camera_from_world * *world;
      std::snprintf(text, sizeof(text), "%s %d  %.1f m", toString(track.cls()), track.id,
                    std::hypot(p.x(), p.z()));
    } else {
      std::snprintf(text, sizeof(text), "%s %d  no depth", toString(track.cls()), track.id);
    }
    drawLabel(image, text, track.last.detection.box.tl(), color);
  }
}

cv::Mat drawBirdsEye(const std::vector<ProjectedPoint>& points, const GroundPlane& ground,
                     const std::vector<Track>& tracks,
                     const Eigen::Isometry3d& world_from_camera, int width) {
  constexpr float kRange = 70.F, kHalfWidth = 13.F;
  const float scale = static_cast<float>(width) / kRange;
  cv::Mat view(static_cast<int>(2 * kHalfWidth * scale), width, CV_8UC3, cv::Scalar(24, 20, 18));
  const auto toPixel = [&](double x, double z) {
    return cv::Point(static_cast<int>(z * scale), static_cast<int>((x + kHalfWidth) * scale));
  };

  for (int distance = 10; distance < static_cast<int>(kRange); distance += 10) {
    const int x = toPixel(0, distance).x;
    cv::line(view, {x, 0}, {x, view.rows}, cv::Scalar(60, 54, 50), 1);
    cv::putText(view, std::to_string(distance) + " m", {x + 4, view.rows - 8},
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(150, 140, 135), 1, cv::LINE_AA);
  }
  for (const auto& p : points) {
    const bool road = ground.height(p.rect) < 0.25F;
    const cv::Point pixel = toPixel(p.rect.x(), p.rect.z());
    if (cv::Rect(0, 0, view.cols, view.rows).contains(pixel)) {
      view.at<cv::Vec3b>(pixel) = road ? cv::Vec3b(70, 62, 58) : cv::Vec3b(190, 180, 175);
    }
  }

  const Eigen::Isometry3d camera_from_world = world_from_camera.inverse();
  for (const auto& track : tracks) {
    const auto world = track.position();
    if (!world) continue;
    const cv::Scalar color = trackColor(track.id);
    std::vector<cv::Point> trail;
    for (const auto& h : track.history) {
      const Eigen::Vector3d p = camera_from_world * h;
      trail.push_back(toPixel(p.x(), p.z()));
    }
    cv::polylines(view, trail, false, color, 2, cv::LINE_AA);
    const Eigen::Vector3d p = camera_from_world * *world;
    const cv::Point center = toPixel(p.x(), p.z());
    cv::circle(view, center, 6, color, cv::FILLED, cv::LINE_AA);
    cv::putText(view, std::to_string(track.id), center + cv::Point(9, 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
  }
  return view;
}

}  // namespace lcf
