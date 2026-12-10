// The map-frame odometry for the controllers: the local filter's odometry plus a smoothly corrected map -> odom.
//
// Subscribes to the local filter's odometry (SLAM-free, the Cartographer prior) and to the SLAM pose (/car_state/pose)
// and publishes odom_map at the local filter's rate. Position and heading are the local pose moved into the map frame by
// MapOdomCorrection; the twist is in the body frame and passed through. Nothing is fed back to the localization and no
// TF is broadcast (Cartographer owns map -> odom). Until the first SLAM pose has arrived nothing is published.
//
// /state_estimation/diagnostics (2 Hz) carries the correction, its drift rate, how far the last pose was from the output,
// the pose outcomes and the pose arrival (rate, lag, age). <output_topic>_jumps (UInt32, latched) counts the times the
// output stepped because the correction was set from a pose; a consumer holding a plan in the map frame (the MPC) should
// drop it when the count changes.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/u_int32.hpp>

#include "state_transforms/angles.hpp"
#include "state_transforms/map_odom_correction.hpp"

using diagnostic_msgs::msg::DiagnosticArray;
using diagnostic_msgs::msg::DiagnosticStatus;
using geometry_msgs::msg::PoseStamped;
using nav_msgs::msg::Odometry;
using state_transforms::MapOdomCorrection;
using state_transforms::Pose2;
using state_transforms::yaw_of;

namespace
{

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

double seconds(const builtin_interfaces::msg::Time & stamp)
{
  return stamp.sec + stamp.nanosec * 1e-9;
}

template<typename ... Args>
std::string format(const char * fmt, Args... args)
{
  char buffer[128];
  std::snprintf(buffer, sizeof(buffer), fmt, args ...);
  return buffer;
}

// Arrival rate, stamp lag and age of one input (the arrival part of ekf_node/diagnostics.py's SensorHealth).
class Arrival
{
public:
  void message(double now, double stamp)
  {
    if (last_ && now > *last_) {
      smooth(interval_, now - *last_);
    }
    if (stamp > 0.0) {
      smooth(lag_, now - stamp);
    }
    last_ = now;
  }
  double rate_hz() const {return interval_ ? 1.0 / *interval_ : 0.0;}
  double lag_ms() const {return lag_ ? 1e3 * *lag_ : kNan;}
  double age(double now) const {return last_ ? now - *last_ : std::numeric_limits<double>::infinity();}

private:
  static void smooth(std::optional<double> & value, double sample)
  {
    value = value ? *value + 0.05 * (sample - *value) : sample;
  }
  std::optional<double> last_, interval_, lag_;
};

}  // namespace

class MapOdomNode : public rclcpp::Node
{
public:
  MapOdomNode()
  : Node("map_odom_node"), correction_(declare_correction())
  {
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "/state_estimation/odom");
    const auto pose_topic = declare_parameter<std::string>("slam_pose_topic", "/car_state/pose");
    const auto output_topic = declare_parameter<std::string>("output_topic", "/state_estimation/odom_map");
    frame_id_ = declare_parameter<std::string>("frame_id", "map");
    // reported pose uncertainty [x, y, yaw], and how fast it grows per second without a SLAM pose
    std_ = declare_parameter<std::vector<double>>("std", {0.05, 0.05, 0.03});
    std_growth_ = declare_parameter<std::vector<double>>("std_growth", {0.1, 0.1, 0.05});
    if (std_.size() != 3 || std_growth_.size() != 3) {
      throw std::invalid_argument("std and std_growth must have three entries [x, y, yaw]");
    }

    pub_ = create_publisher<Odometry>(output_topic, 1);
    diag_pub_ = create_publisher<DiagnosticArray>("/state_estimation/diagnostics", 10);
    jump_pub_ = create_publisher<std_msgs::msg::UInt32>(
      output_topic + "_jumps", rclcpp::QoS(1).reliable().transient_local());
    timer_ = rclcpp::create_timer(
      this, get_clock(), rclcpp::Duration::from_seconds(0.5), [this]() {publish_diagnostics();});
    pose_sub_ = create_subscription<PoseStamped>(
      pose_topic, 10, [this](PoseStamped::ConstSharedPtr msg) {pose_callback(*msg);});
    odom_sub_ = create_subscription<Odometry>(
      odom_topic, 1, [this](Odometry::ConstSharedPtr msg) {odom_callback(*msg);});
    RCLCPP_INFO(
      get_logger(), "Correcting %s with %s -> %s", odom_topic.c_str(), pose_topic.c_str(), output_topic.c_str());
  }

private:
  state_transforms::CorrectionConfig declare_correction()
  {
    state_transforms::CorrectionConfig c;
    c.tau = declare_parameter<double>("tau", c.tau);
    c.smooth = declare_parameter<double>("smooth", c.smooth);
    c.pose_delay = declare_parameter<double>("pose_delay", c.pose_delay);
    c.gate_distance = declare_parameter<double>("gate_distance", c.gate_distance);
    c.gate_angle = declare_parameter<double>("gate_angle", c.gate_angle);
    c.reseed_after = static_cast<int>(declare_parameter<int64_t>("reseed", c.reseed_after));
    return c;
  }

  double now_seconds() {return now().nanoseconds() * 1e-9;}

  void pose_callback(const PoseStamped & msg)
  {
    const double stamp = seconds(msg.header.stamp);
    pose_arrival_.message(now_seconds(), stamp);
    const auto outcome = correction_.add_pose(
      stamp, {msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose.orientation)});
    if (outcome == MapOdomCorrection::Outcome::jumped && correction_.jumps() > 0) {
      RCLCPP_WARN(get_logger(), "SLAM pose disagreed with the map-frame odometry repeatedly; jumped to it");
    }
    if (published_jumps_ != correction_.jumps()) {
      published_jumps_ = correction_.jumps();
      std_msgs::msg::UInt32 out;
      out.data = static_cast<uint32_t>(correction_.jumps());
      jump_pub_->publish(out);
    }
  }

  void odom_callback(const Odometry & msg)
  {
    const double t = seconds(msg.header.stamp);
    odom_arrival_.message(now_seconds(), t);
    const auto & p = msg.pose.pose;
    const Pose2 local{p.position.x, p.position.y, yaw_of(p.orientation)};
    correction_.add_local(t, local);
    if (!correction_.transform()) {
      return;
    }
    const Pose2 pose = correction_.output(local, t);

    Odometry out;
    out.header.stamp = msg.header.stamp;
    out.header.frame_id = frame_id_;
    out.child_frame_id = msg.child_frame_id;
    out.pose.pose.position.x = pose[0];
    out.pose.pose.position.y = pose[1];
    out.pose.pose.orientation.z = std::sin(0.5 * pose[2]);
    out.pose.pose.orientation.w = std::cos(0.5 * pose[2]);
    out.twist = msg.twist;  // body frame: unchanged by the frame change
    // The local filter's position covariance grows without bound (nothing measures its position), which says nothing
    // about where the car is on the map once SLAM pins it: the position uncertainty is the correction's alone. The
    // heading is bounded in the local filter (the IMU heading), so its variance is kept and the correction's added.
    const double stale = std::max(0.0, t - correction_.last_stamp().value_or(t));
    const auto variance = [&](int i) {
        const double s = std_[i] + std_growth_[i] * stale;
        return s * s;
      };
    out.pose.covariance[0] = variance(0);
    out.pose.covariance[7] = variance(1);
    out.pose.covariance[35] = msg.pose.covariance[35] + variance(2);
    pub_->publish(out);
  }

  void publish_diagnostics()
  {
    const double now_s = now_seconds();
    const double pose_age = pose_arrival_.age(now_s), odom_age = odom_arrival_.age(now_s);
    const Pose2 transform = correction_.transform().value_or(Pose2{kNan, kNan, kNan});
    const Pose2 & rate = correction_.rate();
    const Pose2 innovation = correction_.last_innovation().value_or(Pose2{kNan, kNan, kNan});
    const double innovation_m = std::hypot(innovation[0], innovation[1]);
    const auto & counts = correction_.counts();

    DiagnosticStatus status;
    status.name = "map_odom";
    status.hardware_id = "state_estimation";
    const auto report = [&status](uint8_t level, std::string message) {
        status.level = level;
        status.message = std::move(message);
      };
    if (!correction_.transform()) {
      report(DiagnosticStatus::ERROR, "no SLAM pose yet: nothing is published");
    } else if (pose_age > 2.0) {
      report(DiagnosticStatus::ERROR, format("no SLAM pose for %.1f s: the correction is frozen", pose_age));
    } else if (odom_age > 0.5) {
      report(DiagnosticStatus::ERROR, format("no local odometry for %.1f s", odom_age));
    } else if (pose_age > 0.5) {
      report(DiagnosticStatus::WARN, format("SLAM pose is %.1f s old", pose_age));
    } else if (innovation_m > 0.3) {
      report(DiagnosticStatus::WARN, format("the output is %.2f m from the SLAM pose", innovation_m));
    } else {
      report(DiagnosticStatus::OK, "tracking the SLAM pose");
    }
    const std::pair<const char *, double> values[] = {
      {"tx", transform[0]}, {"ty", transform[1]}, {"theta", transform[2]},
      {"rate_x", rate[0]}, {"rate_y", rate[1]}, {"rate_theta", rate[2]},
      {"innovation_m", innovation_m}, {"innovation_yaw", innovation[2]},
      {"updated", counts.updated}, {"gated", counts.gated}, {"jumped", counts.jumped}, {"skipped", counts.skipped},
      {"jumps", correction_.jumps()},
      {"pose_rate_hz", pose_arrival_.rate_hz()}, {"pose_age_s", pose_age}, {"pose_stamp_lag_ms", pose_arrival_.lag_ms()},
      {"odom_rate_hz", odom_arrival_.rate_hz()}, {"odom_age_s", odom_age}};
    for (const auto & [key, value] : values) {
      diagnostic_msgs::msg::KeyValue kv;
      kv.key = key;
      kv.value = std::isnan(value) ? "nan" : format("%.6g", value);
      status.values.push_back(kv);
    }
    DiagnosticArray msg;
    msg.header.stamp = now();
    msg.status.push_back(status);
    diag_pub_->publish(msg);
  }

  MapOdomCorrection correction_;
  std::string frame_id_;
  std::vector<double> std_, std_growth_;
  Arrival pose_arrival_, odom_arrival_;
  std::optional<int> published_jumps_;
  rclcpp::Publisher<Odometry>::SharedPtr pub_;
  rclcpp::Publisher<DiagnosticArray>::SharedPtr diag_pub_;
  rclcpp::Publisher<std_msgs::msg::UInt32>::SharedPtr jump_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Subscription<PoseStamped>::SharedPtr pose_sub_;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MapOdomNode>());
  rclcpp::shutdown();
  return 0;
}
