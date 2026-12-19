// Run detection, fusion and tracking on KITTI sequences and write the results
// in the KITTI tracking format.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <opencv2/imgcodecs.hpp>
#include <sstream>

#include "lcf/detector.hpp"
#include "lcf/fusion.hpp"
#include "lcf/kitti.hpp"
#include "lcf/projection.hpp"
#include "lcf/tracker.hpp"
#include "lcf/visualization.hpp"

namespace fs = std::filesystem;

namespace {

struct Options {
  std::string root, model, output, detections;
  std::vector<std::string> sequences;
  bool use_gpu = true;
  bool save_frames = false;
  bool ego_motion = true;
  lcf::FusionParams fusion;
  lcf::TrackerParams tracker;
};

// Change one parameter from the command line, as name=value.
void setParameter(Options& o, const std::string& text) {
  const auto equals = text.find('=');
  if (equals == std::string::npos) throw std::runtime_error("Expected name=value: " + text);
  const std::string name = text.substr(0, equals);
  const double value = std::stod(text.substr(equals + 1));
  const std::map<std::string, std::function<void()>> setters{
      {"depth_gap", [&] { o.fusion.depth_gap = static_cast<float>(value); }},
      {"car_length", [&] { o.fusion.car_length = static_cast<float>(value); }},
      {"car_width", [&] { o.fusion.car_width = static_cast<float>(value); }},
      {"pedestrian_offset", [&] { o.fusion.pedestrian_offset = static_cast<float>(value); }},
      {"cyclist_offset", [&] { o.fusion.cyclist_offset = static_cast<float>(value); }},
      {"high_score", [&] { o.tracker.high_score = static_cast<float>(value); }},
      {"birth_score", [&] { o.tracker.birth_score = static_cast<float>(value); }},
      {"min_hits", [&] { o.tracker.min_hits = static_cast<int>(value); }},
      {"max_age", [&] { o.tracker.max_age = static_cast<int>(value); }},
      {"associate_3d", [&] { o.tracker.associate_3d = value != 0.0; }},
      {"ego_motion", [&] { o.ego_motion = value != 0.0; }},
      {"min_iou", [&] { o.tracker.min_iou = static_cast<float>(value); }},
      {"car_gate", [&] { o.tracker.gate[0] = value; }},
      {"pedestrian_gate", [&] { o.tracker.gate[1] = value; }},
      {"car_acceleration", [&] { o.tracker.acceleration[0] = value; }},
      {"pedestrian_acceleration", [&] { o.tracker.acceleration[1] = value; }},
  };
  const auto it = setters.find(name);
  if (it == setters.end()) throw std::runtime_error("Unknown parameter: " + name);
  it->second();
}

void usage() {
  std::cerr << "Usage: run_sequence --root DIR --model FILE.onnx --output DIR "
               "[--cpu] [--frames] SEQUENCE...\n"
               "       run_sequence --root DIR --detections DIR --output DIR [--frames] "
               "SEQUENCE...\n"
               "  --detections  reuse the detections of an earlier --output instead of YOLO\n"
               "  --set NAME=VALUE  change a fusion or tracking parameter\n"
               "  --frames  also save every frame drawn (camera and bird's-eye view)\n";
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--root") o.root = value();
    else if (arg == "--model") o.model = value();
    else if (arg == "--output") o.output = value();
    else if (arg == "--detections") o.detections = value();
    else if (arg == "--set") setParameter(o, value());
    else if (arg == "--cpu") o.use_gpu = false;
    else if (arg == "--frames") o.save_frames = true;
    else if (arg.rfind("--", 0) == 0) throw std::runtime_error("Unknown option " + arg);
    else o.sequences.push_back(arg);
  }
  if (o.root.empty() || o.model.empty() == o.detections.empty() || o.output.empty() || o.sequences.empty()) {
    throw std::runtime_error("Missing arguments");
  }
  return o;
}

// Unknown fields take the default values of the KITTI devkit.
void writeResult(std::ostream& out, std::size_t frame, int id, lcf::ObjectClass cls,
                 const cv::Rect2f& box, float score,
                 const std::optional<Eigen::Vector3d>& position) {
  const Eigen::Vector3d p = position.value_or(Eigen::Vector3d::Constant(-1000.0));
  char line[256];
  std::snprintf(line, sizeof(line),
                "%zu %d %s -1 -1 -10 %.2f %.2f %.2f %.2f -1 -1 -1 %.3f %.3f %.3f -10 %.4f\n",
                frame, id, lcf::toString(cls), box.x, box.y, box.x + box.width,
                box.y + box.height, p.x(), p.y(), p.z(), score);
  out << line;
}

// Detections of each frame, from the fusion file of an earlier run.
std::vector<std::vector<lcf::Detection>> readDetections(const fs::path& path,
                                                        std::size_t frames) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open detections: " + path.string());
  std::vector<std::vector<lcf::Detection>> result(frames);
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream s(line);
    std::size_t frame = 0;
    int id = 0;
    std::string cls;
    double ignored = 0;
    float l = 0, t = 0, r = 0, b = 0, score = 0;
    s >> frame >> id >> cls >> ignored >> ignored >> ignored >> l >> t >> r >> b;
    for (int i = 0; i < 7; ++i) s >> ignored;
    if (!(s >> score) || frame >= frames) {
      throw std::runtime_error("Malformed detection in " + path.string() + ": " + line);
    }
    const auto c = cls == "Car"          ? lcf::ObjectClass::kCar
                   : cls == "Pedestrian" ? lcf::ObjectClass::kPedestrian
                                         : lcf::ObjectClass::kCyclist;
    result[frame].push_back({cv::Rect2f(cv::Point2f(l, t), cv::Point2f(r, b)), score, c});
  }
  return result;
}

struct Timer {
  double total_ms = 0.0;
  template <typename F>
  auto operator()(F&& f) {
    const auto start = std::chrono::steady_clock::now();
    auto result = f();
    total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
    return result;
  }
};

}  // namespace

int main(int argc, char** argv) {
  Options options;
  try {
    options = parse(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    usage();
    return EXIT_FAILURE;
  }

  try {
    lcf::DetectorParams detector_params;
    detector_params.use_gpu = options.use_gpu;
    std::optional<lcf::Detector> detector;
    if (options.detections.empty()) {
      detector.emplace(options.model, detector_params);
      // The first inference includes the GPU start-up; keep it out of the timing.
      detector->detect(cv::Mat(375, 1242, CV_8UC3, cv::Scalar::all(114)));
    }

    const fs::path output(options.output);
    fs::create_directories(output / "tracks");
    fs::create_directories(output / "fusion");
    Timer detection_time, fusion_time, tracking_time;
    std::size_t total_frames = 0;

    for (const auto& name : options.sequences) {
      const lcf::KittiSequence sequence(options.root, name);
      const lcf::Calibration& calib = sequence.calibration();
      std::ofstream tracks_file(output / "tracks" / (name + ".txt"));
      std::ofstream fusion_file(output / "fusion" / (name + ".txt"));
      if (!tracks_file || !fusion_file) throw std::runtime_error("Cannot write results");
      const fs::path frames_dir = output / "frames" / name;
      if (options.save_frames) fs::create_directories(frames_dir);

      std::vector<std::vector<lcf::Detection>> stored;
      if (!detector) {
        stored = readDetections(fs::path(options.detections) / "fusion" / (name + ".txt"),
                                sequence.size());
      }
      const cv::Size size = sequence.image(0).size();  // Constant in each sequence.

      lcf::Tracker tracker(options.tracker);
      for (std::size_t i = 0; i < sequence.size(); ++i) {
        cv::Mat image;
        if (detector || options.save_frames) image = sequence.image(i);
        const lcf::PointCloud cloud = sequence.cloud(i);
        // Without ego-motion, every frame is tracked as if the camera stood still.
        const Eigen::Isometry3d& pose =
            sequence.worldFromCamera(options.ego_motion ? i : 0);

        const auto detections = detection_time(
            [&] { return detector ? detector->detect(image) : stored[i]; });
        std::vector<lcf::ProjectedPoint> points;
        lcf::GroundPlane ground;
        const auto objects = fusion_time([&] {
          points = lcf::projectCloud(cloud, calib, size);
          ground = lcf::estimateGround(points);
          return lcf::fuse(detections, points, ground, calib, size, options.fusion);
        });
        const auto tracks = tracking_time([&] { return tracker.update(objects, pose); });

        for (const auto& o : objects) {
          writeResult(fusion_file, i, -1, o.detection.cls, o.detection.box, o.detection.score,
                      o.position);
        }
        const Eigen::Isometry3d camera_from_world = pose.inverse();
        for (const auto& t : tracks) {
          std::optional<Eigen::Vector3d> position;
          if (const auto world = t.position()) position = camera_from_world * *world;
          writeResult(tracks_file, i, t.id, t.cls(), t.last.detection.box,
                      t.last.detection.score, position);
        }
        if (options.save_frames) {
          cv::Mat camera = image.clone(), canvas;
          lcf::drawTracks(camera, tracks, pose);
          cv::vconcat(camera, lcf::drawBirdsEye(points, ground, tracks, pose, camera.cols),
                      canvas);
          char file[32];
          std::snprintf(file, sizeof(file), "%06zu.jpg", i);
          cv::imwrite((frames_dir / file).string(), canvas);
        }
      }
      total_frames += sequence.size();
      std::cout << name << ": " << sequence.size() << " frames\n" << std::flush;
    }
    const auto n = static_cast<double>(total_frames);
    std::printf("Mean time per frame (%s): detection %.2f ms, fusion %.2f ms, tracking %.3f ms\n",
                !detector ? "stored" : options.use_gpu ? "GPU" : "CPU", detection_time.total_ms / n,
                fusion_time.total_ms / n, tracking_time.total_ms / n);
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
