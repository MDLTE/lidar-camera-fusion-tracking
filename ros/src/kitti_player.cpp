// Publish a KITTI tracking sequence as if it came from live sensors.
#include <cv_bridge/cv_bridge.hpp>
#include <cstring>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "lcf/kitti.hpp"

class KittiPlayer : public rclcpp::Node {
 public:
  KittiPlayer()
      : Node("kitti_player"),
        sequence_(declare_parameter("root", "/data/kitti"),
                  declare_parameter("sequence", "0001")),
        loop_(declare_parameter("loop", true)),
        tf_(*this),
        static_tf_(*this) {
    const auto qos = rclcpp::QoS(5);
    image_pub_ = create_publisher<sensor_msgs::msg::Image>("camera/image", qos);
    info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>("camera/camera_info", qos);
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("velodyne/points", qos);

    auto t = tf2::eigenToTransform(sequence_.calibration().rect_from_velo);
    t.header.stamp = now();
    t.header.frame_id = "camera";
    t.child_frame_id = "velodyne";
    static_tf_.sendTransform(t);

    const double rate = declare_parameter("rate", 10.0);  // KITTI was recorded at 10 Hz.
    if (rate <= 0.0) throw std::invalid_argument("rate must be positive");
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate), [this] { publish(); });
    RCLCPP_INFO(get_logger(), "Playing sequence %s: %zu frames", sequence_.name().c_str(),
                sequence_.size());
  }

 private:
  void publish() {
    if (frame_ == sequence_.size()) {
      if (!loop_) {
        timer_->cancel();
        RCLCPP_INFO(get_logger(), "End of the sequence");
        return;
      }
      frame_ = 0;
    }
    std_msgs::msg::Header header;
    header.stamp = now();
    header.frame_id = "camera";

    auto t = tf2::eigenToTransform(sequence_.worldFromCamera(frame_));
    t.header.stamp = header.stamp;
    t.header.frame_id = "world";
    t.child_frame_id = "camera";
    tf_.sendTransform(t);

    const cv::Mat image = sequence_.image(frame_);
    image_pub_->publish(*cv_bridge::CvImage(header, "bgr8", image).toImageMsg());

    sensor_msgs::msg::CameraInfo info;
    info.header = header;
    info.width = static_cast<uint32_t>(image.cols);
    info.height = static_cast<uint32_t>(image.rows);
    const auto& P = sequence_.calibration().P2;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) info.p[r * 4 + c] = P(r, c);
      for (int c = 0; c < 3; ++c) info.k[r * 3 + c] = P(r, c);
      info.r[r * 3 + r] = 1.0;
    }
    info.distortion_model = "plumb_bob";
    info.d.assign(5, 0.0);  // The images are already rectified.
    info_pub_->publish(info);

    // The columns of the matrix already have the memory layout of the message.
    const lcf::PointCloud points = sequence_.cloud(frame_);
    auto cloud = std::make_unique<sensor_msgs::msg::PointCloud2>();
    cloud->header = header;
    cloud->header.frame_id = "velodyne";
    sensor_msgs::PointCloud2Modifier modifier(*cloud);
    using Field = sensor_msgs::msg::PointField;
    modifier.setPointCloud2Fields(4, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1,
                                  Field::FLOAT32, "intensity", 1, Field::FLOAT32);
    modifier.resize(static_cast<std::size_t>(points.cols()));
    if (points.size() > 0) {
      std::memcpy(cloud->data.data(), points.data(),
                  static_cast<std::size_t>(points.size()) * sizeof(float));
    }
    cloud_pub_->publish(std::move(cloud));
    ++frame_;
  }

  lcf::KittiSequence sequence_;
  bool loop_;
  std::size_t frame_ = 0;
  tf2_ros::TransformBroadcaster tf_;
  tf2_ros::StaticTransformBroadcaster static_tf_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    rclcpp::spin(std::make_shared<KittiPlayer>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("kitti_player"), "%s", e.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
