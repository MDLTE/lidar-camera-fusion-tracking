#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "lcf/types.hpp"

namespace lcf {

struct DetectorParams {
  float min_score = 0.1F;  ///< Low on purpose: the tracker also uses weak detections.
  float nms_iou = 0.6F;
  bool use_gpu = true;
};

/// YOLO (COCO classes, Ultralytics output layout) on ONNX Runtime.
class Detector {
 public:
  /// With use_gpu, throws if CUDA is not available instead of falling back.
  explicit Detector(const std::string& model_path, const DetectorParams& params = {});
  ~Detector();
  Detector(Detector&&) noexcept;
  Detector& operator=(Detector&&) noexcept;

  std::vector<Detection> detect(const cv::Mat& bgr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// COCO has no cyclist: join each bicycle with the person riding it. Bicycles
/// left without a rider are parked and are dropped; other people stay pedestrians.
std::vector<Detection> makeCyclists(const std::vector<Detection>& people,
                                    const std::vector<Detection>& bicycles);

}  // namespace lcf
