#include "lcf/kitti.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>

namespace lcf {
namespace fs = std::filesystem;

PointCloud loadPointCloud(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("Cannot open point cloud: " + path);
  const auto bytes = static_cast<std::size_t>(file.tellg());
  constexpr std::size_t kPointBytes = 4 * sizeof(float);
  if (bytes % kPointBytes != 0) throw std::runtime_error("Truncated point cloud: " + path);

  // The file has no header: the number of points comes from its size.
  PointCloud cloud(4, static_cast<Eigen::Index>(bytes / kPointBytes));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(cloud.data()), static_cast<std::streamsize>(bytes));
  if (!file) throw std::runtime_error("Cannot read point cloud: " + path);
  return cloud;
}

std::vector<Label> loadLabels(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open labels: " + path);
  std::vector<Label> labels;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty()) continue;
    std::istringstream s(line);
    Label l;
    double alpha = 0;
    float left = 0, top = 0, right = 0, bottom = 0;
    s >> l.frame >> l.track_id >> l.type >> l.truncated >> l.occluded >> alpha >> left >> top >>
        right >> bottom >> l.dimensions.x() >> l.dimensions.y() >> l.dimensions.z() >>
        l.location.x() >> l.location.y() >> l.location.z() >> l.rotation_y;
    if (!s) throw std::runtime_error("Malformed label in " + path + ": " + line);
    l.box = cv::Rect2f(cv::Point2f(left, top), cv::Point2f(right, bottom));
    labels.push_back(std::move(l));
  }
  return labels;
}

std::vector<Eigen::Isometry3d> loadPoses(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open GPS/IMU data: " + path);
  constexpr double kEarthRadius = 6378137.0;
  constexpr double kRad = M_PI / 180.0;

  std::vector<Eigen::Isometry3d> poses;
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  double scale = 1.0;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty()) continue;
    std::istringstream s(line);
    double lat = 0, lon = 0, alt = 0, roll = 0, pitch = 0, yaw = 0;
    if (!(s >> lat >> lon >> alt >> roll >> pitch >> yaw)) {
      throw std::runtime_error("Malformed GPS/IMU line in " + path);
    }
    // Mercator projection, as in the official KITTI raw devkit.
    if (poses.empty()) scale = std::cos(lat * kRad);
    const Eigen::Vector3d position(
        scale * kEarthRadius * lon * kRad,
        scale * kEarthRadius * std::log(std::tan((90.0 + lat) * kRad / 2.0)), alt);
    if (poses.empty()) origin = position;

    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = position - origin;
    pose.linear() = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                     Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                     Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
                        .toRotationMatrix();
    poses.push_back(pose);
  }
  return poses;
}

KittiSequence::KittiSequence(const std::string& root, const std::string& name)
    : base_(root + "/training"), name_(name) {
  const fs::path images = fs::path(base_) / "image_02" / name;
  if (!fs::is_directory(images)) {
    throw std::runtime_error("No such sequence: " + images.string());
  }
  for (const auto& entry : fs::directory_iterator(images)) {
    if (entry.path().extension() == ".png") ++frames_;
  }
  calib_ = Calibration::load(base_ + "/calib/" + name + ".txt");
  labels_ = loadLabels(base_ + "/label_02/" + name + ".txt");

  const auto imu = loadPoses(base_ + "/oxts/" + name + ".txt");
  if (imu.size() < frames_) throw std::runtime_error("Fewer poses than images in " + name);
  const Eigen::Isometry3d imu_from_camera =
      (calib_.rect_from_velo * calib_.velo_from_imu).inverse();
  for (const auto& pose : imu) world_from_camera_.push_back(pose * imu_from_camera);
}

std::string KittiSequence::path(const std::string& folder, std::size_t frame,
                                const char* ext) const {
  char file[32];
  std::snprintf(file, sizeof(file), "%06zu%s", frame, ext);
  return base_ + "/" + folder + "/" + name_ + "/" + file;
}

cv::Mat KittiSequence::image(std::size_t frame) const {
  const std::string file = path("image_02", frame, ".png");
  cv::Mat image = cv::imread(file, cv::IMREAD_COLOR);
  if (image.empty()) throw std::runtime_error("Cannot read image: " + file);
  return image;
}

PointCloud KittiSequence::cloud(std::size_t frame) const {
  const std::string file = path("velodyne", frame, ".bin");
  if (!fs::exists(file)) return PointCloud(4, 0);
  return loadPointCloud(file);
}

}  // namespace lcf
