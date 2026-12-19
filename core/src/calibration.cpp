#include "lcf/calibration.hpp"

#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace lcf {
namespace {

using RowMajor34 = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;
using RowMajor33 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;

// The file stores rounded rotations; project them back onto SO(3).
Eigen::Matrix3d orthonormalize(const Eigen::Matrix3d& m) {
  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
  return svd.matrixU() * svd.matrixV().transpose();
}

Eigen::Isometry3d toIsometry(const std::vector<double>& v) {
  const RowMajor34 m = Eigen::Map<const RowMajor34>(v.data());
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.linear() = orthonormalize(m.leftCols<3>());
  t.translation() = m.col(3);
  return t;
}

}  // namespace

Calibration Calibration::load(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open calibration file: " + path);

  std::map<std::string, std::vector<double>> entries;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream stream(line);
    std::string key;
    if (!(stream >> key)) continue;
    // Only P0-P3 end in a colon in the tracking benchmark.
    if (key.back() == ':') key.pop_back();
    std::vector<double> values;
    for (double v; stream >> v;) values.push_back(v);
    entries[key] = std::move(values);
  }

  // The object benchmark uses other names for the same matrices.
  const auto get = [&](const std::string& name, const std::string& alias,
                       std::size_t size) -> const std::vector<double>& {
    auto it = entries.find(name);
    if (it == entries.end()) it = entries.find(alias);
    if (it == entries.end() || it->second.size() != size) {
      throw std::runtime_error("Missing or malformed '" + name + "' in " + path);
    }
    return it->second;
  };

  Calibration calib;
  calib.P2 = Eigen::Map<const RowMajor34>(get("P2", "P2", 12).data());
  Eigen::Isometry3d rectification = Eigen::Isometry3d::Identity();
  rectification.linear() = orthonormalize(
      Eigen::Map<const RowMajor33>(get("R_rect", "R0_rect", 9).data()));
  calib.rect_from_velo = rectification * toIsometry(get("Tr_velo_cam", "Tr_velo_to_cam", 12));
  calib.velo_from_imu = toIsometry(get("Tr_imu_velo", "Tr_imu_to_velo", 12));
  return calib;
}

Eigen::Vector3d Calibration::project(const Eigen::Vector3d& point_rect) const {
  const Eigen::Vector3d h = P2 * point_rect.homogeneous();
  return {h.x() / h.z(), h.y() / h.z(), h.z()};
}

}  // namespace lcf
