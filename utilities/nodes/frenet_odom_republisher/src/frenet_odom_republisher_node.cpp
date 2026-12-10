// Publishes the car state in Frenet coordinates of the global trajectory.
//
// Pose and velocity come from /state_estimation/odom; the pose is moved into map with the latest map->odom TF.

#include <cmath>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <f110_msgs/msg/wpnt_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "raceline.hpp"

using f110_msgs::msg::WpntArray;
using nav_msgs::msg::Odometry;

namespace
{

double yaw_of(const geometry_msgs::msg::Quaternion & q)
{
  const double n = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (n < 1e-12) {
    return 0.0;
  }
  return std::atan2(2.0 * (q.x * q.y + q.w * q.z) / n, 1.0 - 2.0 * (q.y * q.y + q.z * q.z) / n);
}

}  // namespace

class FrenetOdomRepublisher : public rclcpp::Node
{
public:
  FrenetOdomRepublisher()
  : Node("frenet_odom_republisher"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
  {
    pub_ = create_publisher<Odometry>("/car_state/frenet/odom", 10);
    // latched, as stack_master's LATCHED_QOS
    waypoints_sub_ = create_subscription<WpntArray>(
      "/global_waypoints", rclcpp::QoS(1).reliable().transient_local(),
      [this](WpntArray::ConstSharedPtr msg) {waypoints_callback(*msg);});
    odom_sub_ = create_subscription<Odometry>(
      "/state_estimation/odom", 10, [this](Odometry::ConstSharedPtr msg) {odom_callback(*msg);});
  }

private:
  void waypoints_callback(const WpntArray & msg)
  {
    std::vector<double> x, y, psi;
    for (const auto & w : msg.wpnts) {
      x.push_back(w.x_m);
      y.push_back(w.y_m);
      psi.push_back(w.psi_rad);
    }
    try {
      raceline_.emplace(x, y, psi);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "Ignoring /global_waypoints: %s", e.what());
    }
  }

  void odom_callback(const Odometry & msg)
  {
    if (!raceline_) {
      return;
    }
    // only map->odom from TF: the whole map->base_link chain lags behind by the localization latency
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_.lookupTransform("map", msg.header.frame_id, tf2::TimePointZero);
    } catch (const tf2::TransformException & e) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000, "map->%s lookup failed: %s", msg.header.frame_id.c_str(), e.what());
      return;
    }
    const auto & t = tf.transform.translation;
    const auto & p = msg.pose.pose.position;
    const auto & v = msg.twist.twist.linear;
    const double yaw = yaw_of(tf.transform.rotation);
    const Raceline::Frenet f = raceline_->convert(
      t.x + std::cos(yaw) * p.x - std::sin(yaw) * p.y, t.y + std::sin(yaw) * p.x + std::cos(yaw) * p.y,
      yaw + yaw_of(msg.pose.pose.orientation), v.x, v.y);

    Odometry out;
    out.header.stamp = msg.header.stamp;
    out.header.frame_id = "frenet";
    out.child_frame_id = std::to_string(f.closest);
    out.pose.pose.position.x = f.s;
    out.pose.pose.position.y = f.d;
    out.twist.twist.linear.x = f.vs;
    out.twist.twist.linear.y = f.vd;
    pub_->publish(out);
  }

  std::optional<Raceline> raceline_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Publisher<Odometry>::SharedPtr pub_;
  rclcpp::Subscription<WpntArray>::SharedPtr waypoints_sub_;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<FrenetOdomRepublisher>());
  rclcpp::shutdown();
  return 0;
}
