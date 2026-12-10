// Transforms the Basalt VIO odometry from the camera-IMU body frame to base_link for the EKF.

#include <cmath>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <tf2/LinearMath/Transform.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

using nav_msgs::msg::Odometry;
using sensor_msgs::msg::Imu;

namespace
{

double seconds(const builtin_interfaces::msg::Time & stamp)
{
  return stamp.sec + stamp.nanosec * 1e-9;
}

template<typename Quaternion, typename Vector>
tf2::Transform transform_of(const Quaternion & q, const Vector & t)
{
  return tf2::Transform(tf2::Quaternion(q.x, q.y, q.z, q.w), tf2::Vector3(t.x, t.y, t.z));
}

}  // namespace

class BasaltToEkf : public rclcpp::Node
{
public:
  BasaltToEkf()
  : Node("basalt_to_ekf"), tf_buffer_(get_clock())
  {
    const auto input_topic = declare_parameter<std::string>("input_topic", "/basalt/odomimu");
    const auto output_topic = declare_parameter<std::string>("output_topic", "/basalt/odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    world_frame_ = declare_parameter<std::string>("world_frame", "odom");
    const auto imu_topic = declare_parameter<std::string>("imu_topic", "/camera/imu");
    tf_timeout_ = declare_parameter<double>("tf_timeout", 30.0);

    pub_ = create_publisher<Odometry>(output_topic, 10);
    imu_sub_ = create_subscription<Imu>(imu_topic, 50, [this](Imu::ConstSharedPtr msg) {imu_callback(*msg);});
    odom_sub_ = create_subscription<Odometry>(
      input_topic, 10, [this](Odometry::ConstSharedPtr msg) {odom_callback(*msg);});
  }

private:
  struct Gyro
  {
    double t;
    tf2::Vector3 omega;
  };

  // The static extrinsic base_link <- camera IMU. Messages are dropped until it is there; after tf_timeout the node dies.
  // The listener only lives until then: following /tf costs more than the rest of the node.
  bool resolve(const std::string & imu_frame)
  {
    if (!tf_listener_) {
      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(tf_buffer_);
    }
    try {
      const auto tf = tf_buffer_.lookupTransform(base_frame_, imu_frame, tf2::TimePointZero);
      base_imu_ = transform_of(tf.transform.rotation, tf.transform.translation);
    } catch (const tf2::TransformException & e) {
      if (!first_lookup_) {
        first_lookup_ = now();
      }
      if ((now() - *first_lookup_).seconds() > tf_timeout_) {
        RCLCPP_FATAL(
          get_logger(), "extrinsic TF %s<-%s unavailable after %.0fs: %s", base_frame_.c_str(), imu_frame.c_str(),
          tf_timeout_, e.what());
        throw std::runtime_error("extrinsic TF lookup failed");
      }
      return false;
    }
    tf_listener_.reset();
    RCLCPP_INFO(get_logger(), "Found extrinsic TF %s<-%s", base_frame_.c_str(), imu_frame.c_str());
    return true;
  }

  // Basalt's odometry carries no angular velocity, so it comes from the raw IMU. The VIO state arrives ~0.3 s after its
  // frame stamp: keep a history and pick the gyro sample at the frame time, not the newest one.
  void imu_callback(const Imu & msg)
  {
    const auto & w = msg.angular_velocity;
    gyro_.push_back({seconds(msg.header.stamp), tf2::Vector3(w.x, w.y, w.z)});
    if (gyro_.size() > 400) {  // ~2 s at 200 Hz
      gyro_.pop_front();
    }
  }

  void odom_callback(const Odometry & msg)
  {
    if (!base_imu_ && !resolve(msg.child_frame_id)) {
      return;
    }
    if (gyro_.empty()) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no IMU angular velocity yet, skipping");
      return;
    }
    const double t = seconds(msg.header.stamp);
    const Gyro * closest = &gyro_.front();
    for (const Gyro & g : gyro_) {
      if (std::abs(g.t - t) < std::abs(closest->t - t)) {
        closest = &g;
      }
    }

    // pose: odom starts at the first base_link pose
    const tf2::Transform world_base =
      transform_of(msg.pose.pose.orientation, msg.pose.pose.position) * base_imu_->inverse();
    if (!odom_world_) {
      odom_world_ = world_base.inverse();
      RCLCPP_INFO(get_logger(), "Initialized world frame alignment");
    }
    const tf2::Transform odom_base = *odom_world_ * world_base;
    const tf2::Quaternion q = odom_base.getRotation();

    // velocity: rotated into base_link, plus the lever-arm term
    const auto & v = msg.twist.twist.linear;
    const tf2::Vector3 omega = base_imu_->getBasis() * closest->omega;
    const tf2::Vector3 v_base =
      base_imu_->getBasis() * tf2::Vector3(v.x, v.y, v.z) - omega.cross(base_imu_->getOrigin());

    Odometry out;
    out.header.stamp = msg.header.stamp;
    out.header.frame_id = world_frame_;
    out.child_frame_id = base_frame_;
    out.pose.pose.position.x = odom_base.getOrigin().x();
    out.pose.pose.position.y = odom_base.getOrigin().y();
    out.pose.pose.position.z = odom_base.getOrigin().z();
    out.pose.pose.orientation.x = q.x();
    out.pose.pose.orientation.y = q.y();
    out.pose.pose.orientation.z = q.z();
    out.pose.pose.orientation.w = q.w();
    out.twist.twist.linear.x = v_base.x();
    out.twist.twist.linear.y = v_base.y();
    out.twist.twist.linear.z = v_base.z();
    out.twist.twist.angular.x = omega.x();
    out.twist.twist.angular.y = omega.y();
    out.twist.twist.angular.z = omega.z();

    // robot_localization floors a variance of 0 to 1e-9 (= absolute trust), so every fused field needs a real value
    // here. Velocities: ~0.1 m/s, gyro: ~0.03 rad/s.
    out.pose.covariance[0] = 0.05;    // x
    out.pose.covariance[7] = 0.05;    // y
    out.pose.covariance[35] = 0.01;   // yaw
    out.twist.covariance[0] = 0.05;   // vx: same weight as the VESC
    out.twist.covariance[7] = 0.01;   // vy
    out.twist.covariance[35] = 0.001;  // vyaw (camera gyro sample)
    pub_->publish(out);
  }

  std::string base_frame_, world_frame_;
  double tf_timeout_{30.0};
  std::optional<rclcpp::Time> first_lookup_;
  std::optional<tf2::Transform> base_imu_, odom_world_;
  std::deque<Gyro> gyro_;

  tf2_ros::Buffer tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<Odometry>::SharedPtr pub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<BasaltToEkf>());
  rclcpp::shutdown();
  return 0;
}
