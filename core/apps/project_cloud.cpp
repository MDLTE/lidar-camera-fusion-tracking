// Draw one LiDAR sweep over its image, colored by distance.
#include <cstdlib>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

#include "lcf/kitti.hpp"
#include "lcf/projection.hpp"
#include "lcf/visualization.hpp"

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "Usage: project_cloud <kitti_root> <sequence> <frame> <output.png>\n";
    return EXIT_FAILURE;
  }
  try {
    const lcf::KittiSequence sequence(argv[1], argv[2]);
    const auto frame = static_cast<std::size_t>(std::stoul(argv[3]));
    cv::Mat image = sequence.image(frame);
    const lcf::PointCloud cloud = sequence.cloud(frame);
    const auto points = lcf::projectCloud(cloud, sequence.calibration(), image.size());
    lcf::drawPoints(image, points);
    if (!cv::imwrite(argv[4], image)) throw std::runtime_error("Cannot write output image");
    std::cout << cloud.cols() << " points in the sweep, " << points.size() << " in the image\n";
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
