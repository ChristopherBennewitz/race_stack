#include <cmath>

#include <gtest/gtest.h>

#include "state_transforms/map_odom_correction.hpp"

using state_transforms::CorrectionConfig;
using state_transforms::MapOdomCorrection;
using state_transforms::Pose2;
using state_transforms::wrap_angle;
using Outcome = MapOdomCorrection::Outcome;

TEST(WrapAngle, StaysInRange)
{
  EXPECT_NEAR(wrap_angle(3.0 * M_PI + 0.1), -M_PI + 0.1, 1e-12);
  EXPECT_NEAR(wrap_angle(-3.0 * M_PI - 0.1), M_PI - 0.1, 1e-12);
  EXPECT_NEAR(wrap_angle(0.3), 0.3, 1e-12);
}

TEST(MapOdomCorrection, PassesTheLocalPoseThroughBeforeTheFirstSlamPose)
{
  MapOdomCorrection corr{CorrectionConfig{}};
  corr.add_local(0.0, {1.0, 2.0, 0.3});
  EXPECT_EQ(corr.output({1.0, 2.0, 0.3}, 0.0), (Pose2{1.0, 2.0, 0.3}));
  EXPECT_FALSE(corr.transform());
}

TEST(MapOdomCorrection, RecoversAConstantOffsetAcrossTheYawWrap)
{
  CorrectionConfig config;
  config.pose_delay = 0.0;
  MapOdomCorrection corr{config};
  const double c = std::cos(0.7), s = std::sin(0.7);
  for (int k = 0; k < 2000; ++k) {
    const double t = 0.01 * k;
    const Pose2 local{2.0 * std::cos(t), 2.0 * std::sin(t), wrap_angle(t + M_PI / 2)};
    const Pose2 expected{
      c * local[0] - s * local[1] + 4.0, s * local[0] + c * local[1] - 2.0, wrap_angle(local[2] + 0.7)};
    corr.add_local(t, local);
    if (k % 2 == 0) {
      corr.add_pose(t, expected);
    }
    if (corr.transform()) {
      const Pose2 out = corr.output(local, t);
      ASSERT_NEAR(out[0], expected[0], 1e-9);
      ASSERT_NEAR(out[1], expected[1], 1e-9);
      ASSERT_NEAR(wrap_angle(out[2] - expected[2]), 0.0, 1e-9);
    }
  }
  EXPECT_EQ(corr.jumps(), 0);
}

TEST(MapOdomCorrection, SkipsRepeatsAndJumpsAfterRepeatedRejections)
{
  CorrectionConfig config;
  config.pose_delay = 0.0;
  config.reseed_after = 3;
  MapOdomCorrection corr{config};
  for (int k = 0; k < 300; ++k) {
    corr.add_local(k * 0.01, {3.0 * k * 0.01, 0.0, 0.0});
  }
  EXPECT_EQ(corr.add_pose(1.0, {3.0, 0.1, 0.0}), Outcome::jumped);  // the first pose seeds it
  EXPECT_EQ(corr.add_pose(1.0, {3.0, 0.1, 0.0}), Outcome::skipped);
  EXPECT_EQ(corr.add_pose(1.02, {3.06, 0.1, 0.0}), Outcome::updated);
  EXPECT_EQ(corr.add_pose(1.04, {9.0, 5.0, 0.0}), Outcome::gated);
  EXPECT_EQ(corr.add_pose(1.06, {9.0, 5.0, 0.0}), Outcome::gated);
  EXPECT_EQ(corr.jumps(), 0);
  EXPECT_EQ(corr.add_pose(1.08, {9.0, 5.0, 0.0}), Outcome::jumped);
  EXPECT_EQ(corr.jumps(), 1);
}

TEST(MapOdomCorrection, SkipsAPoseOlderThanTheHistory)
{
  MapOdomCorrection corr{CorrectionConfig{}};
  corr.add_local(10.0, {0.0, 0.0, 0.0});
  corr.add_local(10.01, {0.03, 0.0, 0.0});
  EXPECT_EQ(corr.add_pose(2.0, {0.0, 0.0, 0.0}), Outcome::skipped);
  EXPECT_FALSE(corr.transform());
}
