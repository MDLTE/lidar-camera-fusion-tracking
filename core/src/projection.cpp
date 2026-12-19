#include "lcf/projection.hpp"

namespace lcf {

std::vector<ProjectedPoint> projectCloud(const PointCloud& cloud, const Calibration& calib,
                                         const cv::Size& image_size, float min_depth) {
  const Eigen::Matrix4f rect_from_velo = calib.rect_from_velo.matrix().cast<float>();
  const Eigen::Matrix<float, 3, 4> P2 = calib.P2.cast<float>();

  std::vector<ProjectedPoint> projected;
  projected.reserve(static_cast<std::size_t>(cloud.cols()) / 4);
  for (Eigen::Index i = 0; i < cloud.cols(); ++i) {
    const Eigen::Vector4f velo(cloud(0, i), cloud(1, i), cloud(2, i), 1.F);
    const Eigen::Vector4f rect = rect_from_velo * velo;
    const Eigen::Vector3f h = P2 * rect;
    // Points behind the camera also give a pixel, so check the depth first.
    // Written this way, NaN is rejected too.
    if (!(h.z() >= min_depth)) continue;
    const float u = h.x() / h.z();
    const float v = h.y() / h.z();
    if (!(u >= 0.F && v >= 0.F && u < static_cast<float>(image_size.width) &&
          v < static_cast<float>(image_size.height))) {
      continue;
    }
    projected.push_back({{u, v}, rect.head<3>(), static_cast<int>(i)});
  }
  return projected;
}

}  // namespace lcf
