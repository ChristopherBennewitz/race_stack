#pragma once

#include <cmath>

namespace state_transforms
{

// Into [-pi, pi).
inline double wrap_angle(double a)
{
  constexpr double two_pi = 2.0 * M_PI;
  double r = std::fmod(a + M_PI, two_pi);
  if (r < 0.0) {
    r += two_pi;
  }
  return r - M_PI;
}

// Yaw of a quaternion message, which need not be normalized (an all-zero one gives 0).
template<typename Quaternion>
double yaw_of(const Quaternion & q)
{
  const double n = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (n < 1e-12) {
    return 0.0;
  }
  return std::atan2(2.0 * (q.x * q.y + q.w * q.z) / n, 1.0 - 2.0 * (q.y * q.y + q.z * q.z) / n);
}

}  // namespace state_transforms
