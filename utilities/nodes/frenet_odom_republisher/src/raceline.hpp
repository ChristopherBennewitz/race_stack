// Cartesian to Frenet on the global trajectory: the part of frenet_conversion's FrenetConverter this node needs, with the
// same results (not-a-knot cubic splines through the waypoints, like scipy's CubicSpline).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

class CubicSpline
{
public:
  CubicSpline(std::vector<double> x, std::vector<double> y)
  : x_(std::move(x)), y_(std::move(y))
  {
    const std::size_t n = x_.size();
    if (n < 4 || y_.size() != n) {
      throw std::invalid_argument("a raceline needs at least 4 waypoints");
    }
    std::vector<double> h(n - 1), slope(n - 1);
    for (std::size_t i = 0; i + 1 < n; ++i) {
      h[i] = x_[i + 1] - x_[i];
      if (!(h[i] > 0.0)) {
        throw std::invalid_argument("two consecutive waypoints coincide");
      }
      slope[i] = (y_[i + 1] - y_[i]) / h[i];
    }
    // tridiagonal system for the derivatives at the knots
    std::vector<double> lower(n), diag(n), upper(n);
    d_.resize(n);
    for (std::size_t i = 1; i + 1 < n; ++i) {
      lower[i] = h[i];
      diag[i] = 2.0 * (h[i - 1] + h[i]);
      upper[i] = h[i - 1];
      d_[i] = 3.0 * (h[i] * slope[i - 1] + h[i - 1] * slope[i]);
    }
    const double first = h[0] + h[1], last = h[n - 2] + h[n - 3];
    diag[0] = h[1];
    upper[0] = first;
    d_[0] = ((h[0] + 2.0 * first) * h[1] * slope[0] + h[0] * h[0] * slope[1]) / first;
    diag[n - 1] = h[n - 3];
    lower[n - 1] = last;
    d_[n - 1] = (h[n - 2] * h[n - 2] * slope[n - 3] + (2.0 * last + h[n - 2]) * h[n - 3] * slope[n - 2]) / last;
    for (std::size_t i = 1; i < n; ++i) {
      const double w = lower[i] / diag[i - 1];
      diag[i] -= w * upper[i - 1];
      d_[i] -= w * d_[i - 1];
    }
    d_[n - 1] /= diag[n - 1];
    for (std::size_t i = n - 1; i-- > 0; ) {
      d_[i] = (d_[i] - upper[i] * d_[i + 1]) / diag[i];
    }
  }

  // Outside the knots the first or last piece is extended.
  double value(double x) const
  {
    const Piece p = piece(x);
    return p.y + p.u * (p.d + p.u * (p.c + p.u * p.b));
  }

  double derivative(double x) const
  {
    const Piece p = piece(x);
    return p.d + p.u * (2.0 * p.c + 3.0 * p.u * p.b);
  }

private:
  struct Piece
  {
    double u, y, d, c, b;
  };

  Piece piece(double x) const
  {
    const auto it = std::upper_bound(x_.begin(), x_.end(), x);
    const auto i = static_cast<std::size_t>(
      std::clamp<std::ptrdiff_t>(it - x_.begin() - 1, 0, static_cast<std::ptrdiff_t>(x_.size()) - 2));
    const double h = x_[i + 1] - x_[i], slope = (y_[i + 1] - y_[i]) / h;
    const double t = (d_[i] + d_[i + 1] - 2.0 * slope) / h;
    return {x - x_[i], y_[i], d_[i], (slope - d_[i]) / h - t, t / h};
  }

  std::vector<double> x_, y_, d_;
};

class Raceline
{
public:
  struct Frenet
  {
    double s, d, vs, vd;
    std::size_t closest;  // index of the nearest waypoint
  };

  Raceline(const std::vector<double> & x, const std::vector<double> & y, std::vector<double> psi)
  : x_(x), y_(y), psi_(std::move(psi)), s_(arc_length(x, y)), spline_x_(s_, x), spline_y_(s_, y) {}

  // The pose (x, y, theta) with body velocity (vx, vy).
  Frenet convert(double x, double y, double theta, double vx, double vy) const
  {
    Frenet out{};
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < x_.size(); ++i) {
      const double distance = (x - x_[i]) * (x - x_[i]) + (y - y_[i]) * (y - y_[i]);
      if (distance < best) {
        best = distance;
        out.closest = i;
      }
    }
    // start at the nearest waypoint and walk along the projection on the tangent
    out.s = static_cast<double>(out.closest) * kWaypointDistance;
    auto [projection, d] = project(x, y, out.s);
    out.d = d;
    constexpr double max_step = kWaypointDistance / (2 * kIterations);
    for (int i = 0; i < kIterations; ++i) {
      const double s = modulo(out.s + projection);
      auto [candidate, candidate_d] = project(x, y, s);
      candidate = std::clamp(candidate, -max_step, max_step);
      if (std::abs(candidate) <= std::abs(projection)) {
        out.s = s;
        out.d = candidate_d;
        projection = candidate;
      }
    }
    const double delta = theta - psi_[out.closest];
    out.vs = vx * std::cos(delta) - vy * std::sin(delta);
    out.vd = vx * std::sin(delta) + vy * std::cos(delta);
    return out;
  }

private:
  static constexpr double kWaypointDistance = 0.1;  // m, the planner's waypoint spacing
  static constexpr int kIterations = 3;

  static std::vector<double> arc_length(const std::vector<double> & x, const std::vector<double> & y)
  {
    std::vector<double> s(x.size(), 0.0);
    for (std::size_t i = 1; i < x.size(); ++i) {
      s[i] = s[i - 1] + std::hypot(x[i] - x[i - 1], y[i] - y[i - 1]);
    }
    return s;
  }

  double modulo(double s) const
  {
    const double r = std::fmod(s, s_.back());
    return r < 0.0 ? r + s_.back() : r;
  }

  // (along the tangent, to its left) from the line at s to the point
  std::pair<double, double> project(double x, double y, double s) const
  {
    double tx = spline_x_.derivative(modulo(s)), ty = spline_y_.derivative(modulo(s));
    const double norm = std::hypot(tx, ty);
    tx /= norm;
    ty /= norm;
    const double dx = x - spline_x_.value(s), dy = y - spline_y_.value(s);
    return {tx * dx + ty * dy, -ty * dx + tx * dy};
  }

  std::vector<double> x_, y_, psi_, s_;
  CubicSpline spline_x_, spline_y_;
};
