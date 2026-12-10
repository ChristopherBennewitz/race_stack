// Publishes the localized car pose (TF map -> base_link) as /car_state/pose.
// Velocity is on /state_estimation/odom, the Frenet state on /car_state/frenet/odom.

#include <chrono>
#include <memory>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

class Carstate : public rclcpp::Node
{
public:
  Carstate()
  : Node("carstate"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
  {
    const double rate_hz = declare_parameter<double>("rate_hz", 80.0);
    pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/car_state/pose", 10);
    // on the node's clock, so it follows use_sim_time
    timer_ = rclcpp::create_timer(
      this, get_clock(), rclcpp::Duration::from_seconds(1.0 / rate_hz), [this]() {publish_pose();});
  }

private:
  void publish_pose()
  {
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_.lookupTransform("map", "base_link", tf2::TimePointZero);
    } catch (const tf2::TransformException & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "map->base_link lookup failed: %s", e.what());
      return;
    }
    geometry_msgs::msg::PoseStamped msg;
    msg.header = tf.header;
    msg.pose.position.x = tf.transform.translation.x;
    msg.pose.position.y = tf.transform.translation.y;
    msg.pose.position.z = tf.transform.translation.z;
    msg.pose.orientation = tf.transform.rotation;
    pub_->publish(msg);
  }

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Carstate>());
  rclcpp::shutdown();
  return 0;
}
