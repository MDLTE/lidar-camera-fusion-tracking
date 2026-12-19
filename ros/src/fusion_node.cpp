// Detect, locate and track objects from synchronized camera and LiDAR messages.
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/synchronizer.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <cv_bridge/cv_bridge.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "lcf/detector.hpp"
#include "lcf/fusion.hpp"
#include "lcf/projection.hpp"
#include "lcf/tracker.hpp"
#include "lcf/visualization.hpp"

using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;
using sensor_msgs::msg::PointCloud2;
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

class FusionNode : public rclcpp::Node {
 public:
  FusionNode() : Node("fusion_node"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_) {
    lcf::DetectorParams params;
    params.use_gpu = declare_parameter("use_gpu", true);
    detector_ = std::make_unique<lcf::Detector>(
        declare_parameter("model", "models/yolov8m.onnx"), params);

    image_pub_ = create_publisher<Image>("fusion/image", 5);
    marker_pub_ = create_publisher<MarkerArray>("fusion/tracks", 5);

    image_sub_.subscribe(this, "camera/image");
    info_sub_.subscribe(this, "camera/camera_info");
    cloud_sub_.subscribe(this, "velodyne/points");
    sync_ = std::make_unique<Synchronizer>(Policy(5), image_sub_, info_sub_, cloud_sub_);
    sync_->registerCallback(&FusionNode::process, this);
    RCLCPP_INFO(get_logger(), "Ready (%s)", params.use_gpu ? "GPU" : "CPU");
  }

 private:
  using Policy = message_filters::sync_policies::ExactTime<Image, CameraInfo, PointCloud2>;
  using Synchronizer = message_filters::Synchronizer<Policy>;

  void process(const Image::ConstSharedPtr& image_msg, const CameraInfo::ConstSharedPtr& info,
               const PointCloud2::ConstSharedPtr& cloud_msg) {
    const auto start = std::chrono::steady_clock::now();
    lcf::Calibration calib;
    Eigen::Isometry3d world_from_camera;
    const std::string& camera = image_msg->header.frame_id;
    try {
      calib.rect_from_velo = tf2::transformToEigen(tf_buffer_.lookupTransform(
          camera, cloud_msg->header.frame_id, tf2::TimePointZero));
      world_from_camera = tf2::transformToEigen(tf_buffer_.lookupTransform(
          "world", camera, image_msg->header.stamp, rclcpp::Duration::from_seconds(0.05)));
    } catch (const tf2::TransformException& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", e.what());
      return;
    }
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) calib.P2(r, c) = info->p[r * 4 + c];
    }

    // The player starts over at the end of the sequence: the jump of the camera
    // would otherwise tie the new objects to the old tracks.
    if (last_pose_ && (last_pose_->inverse() * world_from_camera).translation().norm() > 10.0) {
      tracker_ = lcf::Tracker();
    }
    last_pose_ = world_from_camera;

    cv::Mat image = cv_bridge::toCvCopy(image_msg, "bgr8")->image;
    const auto points = lcf::projectCloud(toCloud(*cloud_msg), calib, image.size());
    const auto ground = lcf::estimateGround(points);
    const auto objects =
        lcf::fuse(detector_->detect(image), points, ground, calib, image.size());
    const auto tracks = tracker_.update(objects, world_from_camera);

    lcf::drawTracks(image, tracks, world_from_camera);
    image_pub_->publish(*cv_bridge::CvImage(image_msg->header, "bgr8", image).toImageMsg());
    marker_pub_->publish(toMarkers(tracks, image_msg->header.stamp));

    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "%zu tracks, %.1f ms per frame",
                         tracks.size(), elapsed.count());
  }

  static lcf::PointCloud toCloud(const PointCloud2& msg) {
    const auto n = static_cast<Eigen::Index>(msg.width) * msg.height;
    lcf::PointCloud cloud(4, n);
    sensor_msgs::PointCloud2ConstIterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z"),
        intensity(msg, "intensity");
    for (Eigen::Index i = 0; i < n; ++i, ++x, ++y, ++z, ++intensity) {
      cloud.col(i) << *x, *y, *z, *intensity;
    }
    return cloud;
  }

  static MarkerArray toMarkers(const std::vector<lcf::Track>& tracks,
                               const builtin_interfaces::msg::Time& stamp) {
    MarkerArray array;
    Marker clear;
    clear.action = Marker::DELETEALL;
    array.markers.push_back(clear);
    for (const auto& track : tracks) {
      const auto position = track.position();
      if (!position) continue;
      const bool car = track.cls() == lcf::ObjectClass::kCar;
      const double height = car ? 1.5 : 1.75;

      Marker m;
      m.header.frame_id = "world";
      m.header.stamp = stamp;
      m.id = track.id;
      const cv::Scalar color = lcf::trackColor(track.id);
      m.color.b = static_cast<float>(color[0] / 255.0);
      m.color.g = static_cast<float>(color[1] / 255.0);
      m.color.r = static_cast<float>(color[2] / 255.0);
      m.color.a = 0.7F;
      m.pose.orientation.w = 1.0;

      // A cylinder, because the orientation of the object is not estimated.
      Marker body = m;
      body.ns = "objects";
      body.type = Marker::CYLINDER;
      body.pose.position = tf2::toMsg(Eigen::Vector3d(*position + Eigen::Vector3d(0, 0, height / 2)));
      body.scale.x = body.scale.y = car ? 1.8 : 0.6;
      body.scale.z = height;
      array.markers.push_back(body);

      Marker label = m;
      label.ns = "labels";
      label.type = Marker::TEXT_VIEW_FACING;
      label.text = std::string(lcf::toString(track.cls())) + " " + std::to_string(track.id);
      label.pose.position = tf2::toMsg(Eigen::Vector3d(*position + Eigen::Vector3d(0, 0, height + 0.8)));
      label.scale.z = 0.9;
      label.color.a = 1.0F;
      array.markers.push_back(label);

      if (track.history.size() > 1) {
        Marker trail = m;
        trail.ns = "trails";
        trail.type = Marker::LINE_STRIP;
        trail.scale.x = 0.15;
        for (const auto& p : track.history) trail.points.push_back(tf2::toMsg(p));
        array.markers.push_back(trail);
      }
    }
    return array;
  }

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  std::unique_ptr<lcf::Detector> detector_;
  lcf::Tracker tracker_;
  std::optional<Eigen::Isometry3d> last_pose_;
  message_filters::Subscriber<Image> image_sub_;
  message_filters::Subscriber<CameraInfo> info_sub_;
  message_filters::Subscriber<PointCloud2> cloud_sub_;
  std::unique_ptr<Synchronizer> sync_;
  rclcpp::Publisher<Image>::SharedPtr image_pub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    rclcpp::spin(std::make_shared<FusionNode>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("fusion_node"), "%s", e.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
