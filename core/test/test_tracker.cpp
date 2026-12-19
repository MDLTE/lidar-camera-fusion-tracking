#include <gtest/gtest.h>

#include <set>

#include "lcf/tracker.hpp"

namespace {

// Camera at the origin of the world, looking along world x.
Eigen::Isometry3d cameraPose(double forward = 0.0) {
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  pose.translation().x() = forward;
  return pose;
}

lcf::FusedObject car(double x, double z, float score = 0.9F) {
  const auto u = static_cast<float>(600 + 700 * x / z), w = static_cast<float>(1300 / z);
  const auto h = static_cast<float>(1050 / z);
  lcf::FusedObject o;
  o.detection = {{u - w / 2, 180, w, h}, score, lcf::ObjectClass::kCar};
  o.position = Eigen::Vector3d(x, 1.65, z);
  return o;
}

}  // namespace

TEST(GroundFilter, LearnsVelocityAndRejectsOutliers) {
  const Eigen::Matrix2d noise = Eigen::Matrix2d::Identity() * 0.01;
  lcf::GroundFilter filter({0, 0}, noise);
  for (int i = 1; i <= 30; ++i) {
    filter.predict(0.1, 1.0);
    EXPECT_TRUE(filter.update({0.5 * i, 0.0}, noise));
  }
  EXPECT_NEAR(filter.velocity().x(), 5.0, 0.1);
  const auto before = filter.position();
  EXPECT_FALSE(filter.update({100, 0}, noise));
  EXPECT_EQ(filter.position(), before);
}

TEST(Tracker, ConfirmsAfterSeveralHits) {
  lcf::TrackerParams params;
  params.min_hits = 3;
  lcf::Tracker tracker(params);
  EXPECT_TRUE(tracker.update({car(0, 20)}, cameraPose()).empty());
  EXPECT_TRUE(tracker.update({car(0, 20)}, cameraPose()).empty());
  EXPECT_EQ(tracker.update({car(0, 20)}, cameraPose()).size(), 1U);
}

TEST(Tracker, KeepsIdsThroughAnOcclusion) {
  lcf::Tracker tracker;
  std::set<int> ids;
  for (int i = 0; i < 40; ++i) {
    std::vector<lcf::FusedObject> objects{car(-3, 20 + 0.5 * i)};
    if (i < 20 || i >= 26) objects.push_back(car(3, 40 - 0.5 * i));
    for (const auto& t : tracker.update(objects, cameraPose())) ids.insert(t.id);
  }
  EXPECT_EQ(ids.size(), 2U);
}

TEST(Tracker, ParkedCarHasNoVelocityWhileTheCameraMoves) {
  lcf::Tracker tracker;
  std::vector<lcf::Track> tracks;
  for (int i = 0; i < 20; ++i) tracks = tracker.update({car(3, 40 - i)}, cameraPose(i));
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_LT(tracks[0].ground->velocity().norm(), 0.2);
  EXPECT_NEAR(tracks[0].position()->x(), 40.0, 0.2);
}

TEST(Tracker, WeakDetectionsExtendTracksButDoNotStartThem) {
  lcf::Tracker tracker;
  for (int i = 0; i < 5; ++i) EXPECT_TRUE(tracker.update({car(0, 20, 0.3F)}, cameraPose()).empty());
  for (int i = 0; i < 3; ++i) tracker.update({car(0, 20)}, cameraPose());
  EXPECT_EQ(tracker.update({car(0, 20, 0.3F)}, cameraPose()).size(), 1U);
}

TEST(Tracker, ForgetsLostObjects) {
  lcf::Tracker tracker;
  int first = 0;
  for (int i = 0; i < 3; ++i) {
    for (const auto& t : tracker.update({car(0, 20)}, cameraPose())) first = t.id;
  }
  for (int i = 0; i < 20; ++i) tracker.update({}, cameraPose());
  int second = 0;
  for (int i = 0; i < 3; ++i) {
    for (const auto& t : tracker.update({car(0, 20)}, cameraPose())) second = t.id;
  }
  EXPECT_NE(first, 0);
  EXPECT_NE(second, 0);
  EXPECT_NE(first, second);
}
