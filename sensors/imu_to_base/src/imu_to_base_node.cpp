// Rotate an IMU message into base_link, synchronously.
//
// Replacement for imu_transformer: that node hands messages through a tf2_ros::MessageFilter, which publishes
// queued messages from the TF thread and fresh ones from the subscription thread, so the output order flips at
// startup. Cartographer CHECK-fails on the first out-of-order IMU stamp.
//
// Here the static extrinsic is looked up once, every message is rotated and published inside its own callback,
// and anything older than the last published stamp is dropped. The gyro is corrected first: the constant bias
// (in the IMU frame) is subtracted and the rate scaled, both per car in stack_master/config/<car>/imu.yaml.
//
// A C++ port of the earlier state_estimation/imu_to_base_node.py, which cost ~15 % of a core at the IMU's
// ~200 Hz; same node name, parameters, topics and output.

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace {

using Covariance = std::array<double, 9>;

// R * C * R^T for a row-major 3x3 covariance.
Covariance rotate_covariance(const tf2::Matrix3x3 & R, const Covariance & C)
{
  const tf2::Matrix3x3 c(C[0], C[1], C[2], C[3], C[4], C[5], C[6], C[7], C[8]);
  const tf2::Matrix3x3 out = R * c * R.transpose();
  Covariance result{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      result[3 * i + j] = out[i][j];
    }
  }
  return result;
}

bool all_zero(const Covariance & C)
{
  for (double v : C) {
    if (v != 0.0) {
      return false;
    }
  }
  return true;
}

Covariance diagonal(double variance)
{
  return {variance, 0.0, 0.0, 0.0, variance, 0.0, 0.0, 0.0, variance};
}

}  // namespace

class ImuToBase : public rclcpp::Node
{
public:
  ImuToBase()
  : Node("imu_to_base"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
  {
    const auto input_topic = declare_parameter<std::string>("input_topic", "/sensors/imu/raw");
    const auto output_topic = declare_parameter<std::string>("output_topic", "/imu");
    target_frame_ = declare_parameter<std::string>("target_frame", "base_link");
    // used when the driver sends zero covariance (vesc_driver does): robot_localization would floor 0 to 1e-9 and
    // trust the sensor absolutely
    const double gyro_stddev = declare_parameter<double>("gyro_stddev", 0.03);    // rad/s
    const double accel_stddev = declare_parameter<double>("accel_stddev", 0.3);   // m/s^2
    gyro_fallback_ = diagonal(gyro_stddev * gyro_stddev);
    accel_fallback_ = diagonal(accel_stddev * accel_stddev);
    // constant gyro offset in the IMU frame, measured at standstill (per car, stack_master/config/<car>/imu.yaml)
    const auto bias = declare_parameter<std::vector<double>>("gyro_bias", {0.0, 0.0, 0.0});
    if (bias.size() != 3) {
      throw std::invalid_argument("gyro_bias must have three entries [x, y, z]");
    }
    gyro_bias_ = tf2::Vector3(bias[0], bias[1], bias[2]);
    // multiplies the bias-corrected rate: integrated gyro yaw / cartographer yaw over whole laps
    gyro_scale_ = declare_parameter<double>("gyro_scale", 1.0);

    pub_ = create_publisher<sensor_msgs::msg::Imu>(output_topic, 10);
    sub_ = create_subscription<sensor_msgs::msg::Imu>(
      input_topic, 50, [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {callback(*msg);});
  }

private:
  // Looks up the static target <- imu rotation once.
  bool resolve(const std::string & frame)
  {
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_.lookupTransform(target_frame_, frame, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return false;
    }
    const auto & r = tf.transform.rotation;
    const tf2::Quaternion q(r.x, r.y, r.z, r.w);
    R_ = tf2::Matrix3x3(q);
    q_inv_ = q.inverse();
    RCLCPP_INFO(get_logger(), "Found extrinsic %s <- %s", target_frame_.c_str(), frame.c_str());
    return true;
  }

  void callback(const sensor_msgs::msg::Imu & msg)
  {
    if (!R_ && !resolve(msg.header.frame_id)) {
      return;  // no queue: dropping keeps the output ordered
    }
    const int64_t stamp_ns = static_cast<int64_t>(msg.header.stamp.sec) * 1000000000LL + msg.header.stamp.nanosec;
    if (stamp_ns < last_stamp_ns_) {
      return;
    }
    last_stamp_ns_ = stamp_ns;

    const tf2::Matrix3x3 & R = *R_;
    sensor_msgs::msg::Imu out;
    out.header.stamp = msg.header.stamp;
    out.header.frame_id = target_frame_;

    const auto & g = msg.angular_velocity;
    const tf2::Vector3 w = R * ((tf2::Vector3(g.x, g.y, g.z) - gyro_bias_) * gyro_scale_);
    out.angular_velocity.x = w.x();
    out.angular_velocity.y = w.y();
    out.angular_velocity.z = w.z();

    const auto & acc = msg.linear_acceleration;
    const tf2::Vector3 a = R * tf2::Vector3(acc.x, acc.y, acc.z);
    out.linear_acceleration.x = a.x();
    out.linear_acceleration.y = a.y();
    out.linear_acceleration.z = a.z();

    // R_world_target = R_world_imu * R_imu_target
    const auto & o = msg.orientation;
    const tf2::Quaternion q = tf2::Quaternion(o.x, o.y, o.z, o.w) * q_inv_;
    out.orientation.x = q.x();
    out.orientation.y = q.y();
    out.orientation.z = q.z();
    out.orientation.w = q.w();

    out.orientation_covariance = rotate_covariance(R, msg.orientation_covariance);
    out.angular_velocity_covariance = rotate_covariance(
      R, all_zero(msg.angular_velocity_covariance) ? gyro_fallback_ : msg.angular_velocity_covariance);
    out.linear_acceleration_covariance = rotate_covariance(
      R, all_zero(msg.linear_acceleration_covariance) ? accel_fallback_ : msg.linear_acceleration_covariance);

    pub_->publish(out);
  }

  std::string target_frame_;
  tf2::Vector3 gyro_bias_;
  double gyro_scale_{1.0};
  Covariance gyro_fallback_{};
  Covariance accel_fallback_{};

  std::optional<tf2::Matrix3x3> R_;  // target <- imu rotation
  tf2::Quaternion q_inv_;            // imu <- target, for the orientation
  int64_t last_stamp_ns_{-1};

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ImuToBase>());
  rclcpp::shutdown();
  return 0;
}
