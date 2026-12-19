#include "lcf/detector.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace lcf {
namespace {

enum CocoClass { kPerson = 0, kBicycle = 1, kCocoCar = 2, kBus = 5, kTruck = 7 };

struct RawDetection {
  cv::Rect2f box;
  float score;
  int coco;
};

// Car, bus and truck compete in the same group, so that a truck is not also
// reported as a car.
int nmsGroup(int coco) { return coco == kPerson || coco == kBicycle ? coco : kCocoCar; }

std::vector<RawDetection> nonMaximumSuppression(std::vector<RawDetection> candidates,
                                                float max_iou) {
  std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.score > b.score; });
  std::vector<RawDetection> kept;
  for (const auto& c : candidates) {
    const bool overlaps = std::any_of(kept.begin(), kept.end(), [&](const auto& k) {
      return nmsGroup(k.coco) == nmsGroup(c.coco) && iou(k.box, c.box) > max_iou;
    });
    if (!overlaps) kept.push_back(c);
  }
  return kept;
}

}  // namespace

std::vector<Detection> makeCyclists(const std::vector<Detection>& people,
                                    const std::vector<Detection>& bicycles) {
  struct Pair {
    std::size_t person, bicycle;
    float overlap;
  };
  std::vector<Pair> pairs;
  for (std::size_t p = 0; p < people.size(); ++p) {
    const cv::Rect2f& a = people[p].box;
    for (std::size_t b = 0; b < bicycles.size(); ++b) {
      const cv::Rect2f& c = bicycles[b].box;
      const float shared = std::min(a.x + a.width, c.x + c.width) - std::max(a.x, c.x);
      const float overlap = shared / std::min(a.width, c.width);
      const float feet = a.y + a.height;
      const float wheels = c.y + c.height;
      // A rider sits over the bicycle: aligned sideways, head above the
      // handlebar, and feet between the top of the bicycle and the ground.
      const bool riding = overlap > 0.6F && a.y < c.y && feet > c.y + 0.2F * c.height &&
                          feet < wheels + 0.1F * a.height && c.height < 1.2F * a.height;
      if (riding) pairs.push_back({p, b, overlap});
    }
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const Pair& x, const Pair& y) { return x.overlap > y.overlap; });

  std::vector<bool> rider(people.size(), false), used(bicycles.size(), false);
  std::vector<Detection> result;
  for (const auto& pair : pairs) {
    if (rider[pair.person] || used[pair.bicycle]) continue;
    rider[pair.person] = used[pair.bicycle] = true;
    result.push_back({people[pair.person].box | bicycles[pair.bicycle].box,
                      std::max(people[pair.person].score, bicycles[pair.bicycle].score),
                      ObjectClass::kCyclist});
  }
  for (std::size_t p = 0; p < people.size(); ++p) {
    if (!rider[p]) result.push_back(people[p]);
  }
  return result;
}

struct Detector::Impl {
  DetectorParams params;
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "lcf"};
  mutable Ort::Session session{nullptr};
  std::string input_name, output_name;
  int height = 0, width = 0;
};

Detector::Detector(const std::string& model_path, const DetectorParams& params)
    : impl_(std::make_unique<Impl>()) {
  impl_->params = params;
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (params.use_gpu) options.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
  impl_->session = Ort::Session(impl_->env, model_path.c_str(), options);

  Ort::AllocatorWithDefaultOptions allocator;
  impl_->input_name = impl_->session.GetInputNameAllocated(0, allocator).get();
  impl_->output_name = impl_->session.GetOutputNameAllocated(0, allocator).get();
  const auto shape =
      impl_->session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 4 || shape[2] <= 0 || shape[3] <= 0) {
    throw std::runtime_error("The model needs a fixed NCHW input: " + model_path);
  }
  impl_->height = static_cast<int>(shape[2]);
  impl_->width = static_cast<int>(shape[3]);
}

Detector::~Detector() = default;
Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;

std::vector<Detection> Detector::detect(const cv::Mat& bgr) const {
  const int W = impl_->width, H = impl_->height;
  // Letterbox: keep the aspect ratio and pad the rest with gray.
  const float scale = std::min(static_cast<float>(W) / static_cast<float>(bgr.cols),
                               static_cast<float>(H) / static_cast<float>(bgr.rows));
  const int w = std::min(W, cvRound(static_cast<float>(bgr.cols) * scale));
  const int h = std::min(H, cvRound(static_cast<float>(bgr.rows) * scale));
  const int left = (W - w) / 2, top = (H - h) / 2;
  cv::Mat input(H, W, CV_8UC3, cv::Scalar::all(114));
  cv::resize(bgr, input(cv::Rect(left, top, w, h)), cv::Size(w, h), 0, 0, cv::INTER_LINEAR);

  const std::size_t plane = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  std::vector<float> tensor(3 * plane);
  for (int y = 0; y < H; ++y) {
    const auto* row = input.ptr<cv::Vec3b>(y);
    for (int x = 0; x < W; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * W + x;
      for (int c = 0; c < 3; ++c) tensor[c * plane + i] = row[x][2 - c] / 255.F;  // BGR to RGB
    }
  }

  const std::array<int64_t, 4> shape{1, 3, H, W};
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const Ort::Value value = Ort::Value::CreateTensor<float>(memory, tensor.data(), tensor.size(),
                                                           shape.data(), shape.size());
  const char* inputs[] = {impl_->input_name.c_str()};
  const char* outputs[] = {impl_->output_name.c_str()};
  const auto result = impl_->session.Run(Ort::RunOptions{nullptr}, inputs, &value, 1, outputs, 1);

  // Output [1, 4 + classes, candidates]: cx, cy, w, h and a score per class.
  const auto out_shape = result[0].GetTensorTypeAndShapeInfo().GetShape();
  if (out_shape.size() != 3 || out_shape[1] != 84) {
    throw std::runtime_error("Unexpected YOLO output; export a COCO detection model");
  }
  const auto n = static_cast<std::size_t>(out_shape[2]);
  const cv::Mat out(84, static_cast<int>(n), CV_32F,
                    const_cast<float*>(result[0].GetTensorData<float>()));

  // Best class of each candidate, walking the matrix by rows (as it is stored).
  std::vector<float> best(n, 0.F);
  std::vector<int> cls(n, -1);
  for (int c = 0; c < 80; ++c) {
    const float* scores = out.ptr<float>(4 + c);
    for (std::size_t i = 0; i < n; ++i) {
      if (scores[i] > best[i]) {
        best[i] = scores[i];
        cls[i] = c;
      }
    }
  }

  std::vector<RawDetection> candidates;
  const cv::Rect2f bounds(0.F, 0.F, static_cast<float>(bgr.cols), static_cast<float>(bgr.rows));
  for (std::size_t i = 0; i < n; ++i) {
    const int c = cls[i];
    if (best[i] < impl_->params.min_score) continue;
    if (c != kPerson && c != kBicycle && c != kCocoCar && c != kBus && c != kTruck) continue;
    const int col = static_cast<int>(i);
    const float bw = out.at<float>(2, col) / scale, bh = out.at<float>(3, col) / scale;
    const float cx = (out.at<float>(0, col) - static_cast<float>(left)) / scale;
    const float cy = (out.at<float>(1, col) - static_cast<float>(top)) / scale;
    const cv::Rect2f box = cv::Rect2f(cx - bw / 2, cy - bh / 2, bw, bh) & bounds;
    if (box.area() > 0.F) candidates.push_back({box, best[i], c});
  }

  std::vector<Detection> people, bicycles, detections;
  for (const auto& d : nonMaximumSuppression(std::move(candidates), impl_->params.nms_iou)) {
    if (d.coco == kPerson) people.push_back({d.box, d.score, ObjectClass::kPedestrian});
    if (d.coco == kBicycle) bicycles.push_back({d.box, d.score, ObjectClass::kCyclist});
    if (d.coco == kCocoCar) detections.push_back({d.box, d.score, ObjectClass::kCar});
  }
  const auto vulnerable = makeCyclists(people, bicycles);
  detections.insert(detections.end(), vulnerable.begin(), vulnerable.end());
  return detections;
}

}  // namespace lcf
