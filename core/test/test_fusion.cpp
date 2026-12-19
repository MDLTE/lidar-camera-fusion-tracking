#include <gtest/gtest.h>

#include <cmath>

#include "lcf/detector.hpp"
#include "lcf/fusion.hpp"

namespace {

constexpr float kF = 700.F, kCx = 600.F, kCy = 180.F;
const cv::Size kImage(1242, 375);

lcf::Calibration camera() {
  lcf::Calibration c;
  c.P2 << kF, 0, kCx, 0, 0, kF, kCy, 0, 0, 0, 1, 0;
  return c;
}

void add(std::vector<lcf::ProjectedPoint>& points, float x, float y, float z) {
  points.push_back({{kF * x / z + kCx, kF * y / z + kCy}, {x, y, z},
                    static_cast<int>(points.size())});
}

// A wall of points facing the camera.
void addPanel(std::vector<lcf::ProjectedPoint>& points, float x0, float x1, float y0, float y1,
              float z, float step) {
  for (float x = x0; x <= x1; x += step) {
    for (float y = y0; y <= y1; y += step) add(points, x, y, z);
  }
}

}  // namespace

TEST(Ground, FindsASlopedRoadUnderClutter) {
  std::vector<lcf::ProjectedPoint> points;
  for (float z = 5; z < 35; z += 0.5F) {
    for (float x = -6; x < 6; x += 0.5F) add(points, x, 1.65F - 0.02F * z, z);
  }
  addPanel(points, -2, 2, 0.2F, 1.2F, 12, 0.1F);
  const auto ground = lcf::estimateGround(points);
  EXPECT_NEAR(ground.yAt(0, 10), 1.45, 0.03);
  EXPECT_NEAR(ground.yAt(0, 30), 1.05, 0.03);
}

TEST(Ground, FallsBackToAFlatRoad) {
  EXPECT_FLOAT_EQ(lcf::estimateGround({}).yAt(3, 20), 1.65F);
}

TEST(Fuse, IgnoresRoadAndBackground) {
  std::vector<lcf::ProjectedPoint> points;
  addPanel(points, -0.9F, 0.9F, 0.2F, 1.3F, 15, 0.1F);  // Rear of a car.
  addPanel(points, -6, 6, -1, 1, 40, 0.5F);             // Building behind it.
  for (float z = 8; z < 30; z += 0.2F) add(points, 0, 1.65F, z);
  const cv::Rect2f box(kCx - 42, kCy + 5, 84, 72);
  const auto objects =
      lcf::fuse({{box, 0.9F, lcf::ObjectClass::kCar}}, points, {}, camera(), kImage);
  ASSERT_EQ(objects.size(), 1U);
  ASSERT_TRUE(objects[0].position);
  // A narrow car is seen from behind: the center is about half a length away.
  EXPECT_NEAR(objects[0].position->z(), 15 + 2.05, 0.1);
  EXPECT_NEAR(objects[0].position->x(), 0.0, 0.05);
  EXPECT_NEAR(objects[0].position->y(), 1.65, 0.01);
}

TEST(Fuse, CarSeenFromTheSideHasItsCenterCloser) {
  std::vector<lcf::ProjectedPoint> points;
  addPanel(points, -2.1F, 2.1F, 0.2F, 1.3F, 15, 0.1F);
  const cv::Rect2f box(kCx - 98, kCy + 5, 196, 72);
  const auto objects =
      lcf::fuse({{box, 0.9F, lcf::ObjectClass::kCar}}, points, {}, camera(), kImage);
  ASSERT_TRUE(objects[0].position);
  EXPECT_NEAR(objects[0].position->z(), 15 + 0.85, 0.1);
}

TEST(Fuse, NoPointsMeansNoPosition) {
  const auto objects = lcf::fuse({{{100, 100, 50, 50}, 0.9F, lcf::ObjectClass::kCar}}, {}, {},
                                 camera(), kImage);
  ASSERT_EQ(objects.size(), 1U);
  EXPECT_FALSE(objects[0].position);
}

TEST(Cyclist, JoinsRiderAndDropsParkedBicycle) {
  using lcf::ObjectClass;
  const std::vector<lcf::Detection> people{{{100, 50, 40, 100}, 0.8F, ObjectClass::kPedestrian},
                                           {{400, 50, 40, 100}, 0.7F, ObjectClass::kPedestrian}};
  const std::vector<lcf::Detection> bicycles{{{95, 100, 50, 70}, 0.6F, ObjectClass::kCyclist},
                                             {{700, 100, 80, 60}, 0.9F, ObjectClass::kCyclist}};
  const auto result = lcf::makeCyclists(people, bicycles);
  ASSERT_EQ(result.size(), 2U);
  EXPECT_EQ(result[0].cls, ObjectClass::kCyclist);
  EXPECT_FLOAT_EQ(result[0].box.x, 95.F);
  EXPECT_FLOAT_EQ(result[0].box.height, 120.F);
  EXPECT_EQ(result[1].cls, ObjectClass::kPedestrian);
}
