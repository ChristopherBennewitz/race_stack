// A map-frame pose as smooth as the local odometry: the local pose plus a slowly corrected map -> odom.
//
// C++ version of state_estimation/ekf_node/map_odom_correction.py, which explains the filter and stays the one the
// offline tools replay (misc/ekf_correction_sweep.py). Change both together. No ROS here.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <optional>

#include "state_transforms/angles.hpp"

namespace state_transforms
{

using Pose2 = std::array<double, 3>;  // x, y, yaw

// The recent local poses, interpolated linearly (the yaw along the shorter way round).
class PoseHistory
{
public:
  explicit PoseHistory(double horizon)
  : horizon_(horizon) {}

  void record(double t, const Pose2 & pose)
  {
    if (!entries_.empty() && t <= entries_.back().t) {
      return;
    }
    entries_.push_back({t, pose});
    while (entries_.size() > 2 && entries_[1].t < t - horizon_) {
      entries_.pop_front();
    }
  }

  // Empty if the history does not reach back to t; past the newest entry that one is held.
  std::optional<Pose2> at(double t) const
  {
    if (entries_.size() < 2 || t < entries_.front().t) {
      return std::nullopt;
    }
    const auto it = std::lower_bound(
      entries_.begin(), entries_.end(), t, [](const Entry & e, double value) {return e.t < value;});
    if (it == entries_.end()) {
      return entries_.back().pose;
    }
    if (it == entries_.begin()) {
      return entries_.front().pose;
    }
    const Entry & a = *(it - 1);
    const Entry & b = *it;
    const double f = (t - a.t) / (b.t - a.t);
    return Pose2{
      a.pose[0] + f * (b.pose[0] - a.pose[0]), a.pose[1] + f * (b.pose[1] - a.pose[1]),
      a.pose[2] + f * wrap_angle(b.pose[2] - a.pose[2])};
  }

private:
  struct Entry
  {
    double t;
    Pose2 pose;
  };
  double horizon_;
  std::deque<Entry> entries_;
};

// Defaults: CORRECTION in state_estimation/ekf_node/defaults.py, where they are explained.
struct CorrectionConfig
{
  double tau{0.15};
  double smooth{0.05};
  double pose_delay{0.01};
  double gate_distance{2.0};
  double gate_angle{1.0};
  int reseed_after{15};
  double horizon{2.0};
};

class MapOdomCorrection
{
public:
  enum class Outcome {updated, gated, jumped, skipped};
  struct Counts
  {
    int updated{0}, gated{0}, jumped{0}, skipped{0};
  };

  explicit MapOdomCorrection(const CorrectionConfig & config)
  : config_(config), history_(config.horizon) {}

  // The local filter's base_link pose in the odom frame at time t.
  void add_local(double t, const Pose2 & pose) {history_.record(t, pose);}

  // One SLAM base_link pose in the map frame.
  Outcome add_pose(double stamp, const Pose2 & pose)
  {
    const Outcome outcome = process(stamp, pose);
    switch (outcome) {
      case Outcome::updated: ++counts_.updated; break;
      case Outcome::gated: ++counts_.gated; break;
      case Outcome::jumped: ++counts_.jumped; break;
      case Outcome::skipped: ++counts_.skipped; break;
    }
    return outcome;
  }

  // A local pose at time t in the map frame, through the output lag. Call with increasing t.
  Pose2 output(const Pose2 & pose, double t)
  {
    if (!transform_ || config_.smooth <= 0.0) {
      return to_map(pose, t);
    }
    const Pose2 target = extrapolated(t);
    if (!lag_) {
      lag_ = target;
    } else if (t > lag_time_) {
      const double weight = 1.0 - std::exp(-(t - lag_time_) / config_.smooth);
      (*lag_)[0] += weight * (target[0] - (*lag_)[0]);
      (*lag_)[1] += weight * (target[1] - (*lag_)[1]);
      (*lag_)[2] += weight * wrap_angle(target[2] - (*lag_)[2]);
    }
    lag_time_ = t;
    Pose2 transform = *lag_;
    for (int i = 0; i < 3; ++i) {
      transform[i] += rate_[i] * config_.smooth;  // the lag trails a ramp by rate * smooth
    }
    return apply(transform, pose);
  }

  // A local pose at time t in the map frame without the output lag (unchanged until the first SLAM pose).
  Pose2 to_map(const Pose2 & pose, double t) const {return transform_ ? apply(extrapolated(t), pose) : pose;}

  const std::optional<Pose2> & transform() const {return transform_;}
  const Pose2 & rate() const {return rate_;}
  const std::optional<Pose2> & last_innovation() const {return last_innovation_;}
  const std::optional<double> & last_stamp() const {return last_stamp_;}
  const Counts & counts() const {return counts_;}
  int jumps() const {return jumps_;}

private:
  static constexpr double kMaxExtrapolation = 0.2;  // s: the correction does not run away when the poses stop

  static Pose2 apply(const Pose2 & transform, const Pose2 & pose)
  {
    const double c = std::cos(transform[2]), s = std::sin(transform[2]);
    return {
      c * pose[0] - s * pose[1] + transform[0], s * pose[0] + c * pose[1] + transform[1],
      wrap_angle(pose[2] + transform[2])};
  }

  Pose2 extrapolated(double t) const
  {
    const double dt = std::clamp(t - time_, -kMaxExtrapolation, kMaxExtrapolation);
    return {
      (*transform_)[0] + rate_[0] * dt, (*transform_)[1] + rate_[1] * dt, (*transform_)[2] + rate_[2] * dt};
  }

  void set(const Pose2 & transform, double stamp, double t)
  {
    transform_ = transform;
    rate_ = {0.0, 0.0, 0.0};
    time_ = t;
    last_stamp_ = stamp;
    lag_.reset();  // a jump is followed at once
  }

  Outcome process(double stamp, const Pose2 & pose)
  {
    if (last_stamp_ && stamp <= *last_stamp_) {
      return Outcome::skipped;  // a republished stamp carries no new scan match
    }
    const double t = stamp - config_.pose_delay;
    const auto local = history_.at(t);
    if (!local) {
      return Outcome::skipped;
    }
    // the transform that takes the local pose onto the SLAM pose
    const double theta = wrap_angle(pose[2] - (*local)[2]);
    const double c = std::cos(theta), s = std::sin(theta);
    const Pose2 observed{
      pose[0] - (c * (*local)[0] - s * (*local)[1]), pose[1] - (s * (*local)[0] + c * (*local)[1]), theta};
    if (!transform_) {
      set(observed, stamp, t);
      return Outcome::jumped;
    }
    const Pose2 predicted = to_map(*local, t);
    const Pose2 innovation{pose[0] - predicted[0], pose[1] - predicted[1], wrap_angle(pose[2] - predicted[2])};
    last_innovation_ = innovation;
    if (std::hypot(innovation[0], innovation[1]) > config_.gate_distance ||
      std::abs(innovation[2]) > config_.gate_angle)
    {
      if (++streak_ >= config_.reseed_after) {
        set(observed, stamp, t);
        ++jumps_;
        streak_ = 0;
        return Outcome::jumped;
      }
      return Outcome::gated;
    }
    streak_ = 0;
    const double dt = t - time_;
    const double r = config_.tau > 0.0 ? std::exp(-(stamp - *last_stamp_) / config_.tau) : 0.0;
    const double g = 1.0 - r * r, h = (1.0 - r) * (1.0 - r);  // critically damped alpha-beta gains
    for (int i = 0; i < 3; ++i) {
      double ahead = (*transform_)[i] + rate_[i] * dt;
      double error = observed[i] - ahead;
      if (i == 2) {
        error = wrap_angle(error);
      }
      ahead += g * error;
      (*transform_)[i] = i == 2 ? wrap_angle(ahead) : ahead;
      rate_[i] += h / dt * error;
    }
    time_ = t;
    last_stamp_ = stamp;
    return Outcome::updated;
  }

  CorrectionConfig config_;
  PoseHistory history_;
  std::optional<Pose2> transform_;  // map <- odom at time_
  Pose2 rate_{0.0, 0.0, 0.0};       // its change per second
  double time_{0.0};
  std::optional<double> last_stamp_;
  std::optional<Pose2> last_innovation_;
  std::optional<Pose2> lag_;  // the lagged transform, at lag_time_
  double lag_time_{0.0};
  int streak_{0};
  int jumps_{0};
  Counts counts_;
};

}  // namespace state_transforms
