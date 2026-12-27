"""Builds the policy's observation from the car's centerline and state estimate (numpy, no ROS)."""

import numpy as np
import torch

from controller.frames import pose_in_frame  # noqa: F401  (re-exported)
from controller.rl.policy import HISTORY_DIM, OBSTACLE_DIM


def _signed_area(xy):
    return 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


class Centerline:
    """A closed centerline with per-point track widths, tracking the nearest point incrementally.

    Mirrors `f1tenth_sim.track.Track.lookahead_waypoints`: the waypoints are the next `n` centerline
    *indices* (the sim's centerline is spaced ~0.1 m, as is the stack's `/centerline_waypoints`),
    expressed in the body frame as (x_rel, y_rel, d_left, d_right).
    """

    def __init__(self, xy, d_left, d_right, window=50, max_window_dist=2.0, direction='ccw'):
        xy = np.asarray(xy, dtype=np.float64)
        d_left = np.asarray(d_left, dtype=np.float64)
        d_right = np.asarray(d_right, dtype=np.float64)
        if direction not in ('ccw', 'cw'):
            raise ValueError("direction must be 'ccw' or 'cw'")
        # Mirrors `Track._orient_centerline`: the centerline is re-ordered to the driving direction the policy
        # was trained for (the sim trains counter-clockwise by default). Reversing also swaps which side is left.
        if (_signed_area(xy) > 0.0) != (direction == 'ccw'):
            xy, d_left, d_right = xy[::-1].copy(), d_right[::-1].copy(), d_left[::-1].copy()
        self.xy, self.d_left, self.d_right = xy, d_left, d_right
        self.n = len(self.xy)
        step = np.roll(xy, -1, axis=0) - xy
        lengths = np.hypot(step[:, 0], step[:, 1])
        self.length = float(lengths.sum())
        self.s = np.cumsum(lengths) - lengths  # arc length at each point
        self.tangent = step / np.maximum(lengths, 1e-9)[:, None]
        self.window = window
        self.max_window_dist = max_window_dist
        self.idx = None

    def nearest(self, x, y):
        """Index of the centerline point nearest (x, y); a windowed search around the last match,
        falling back to a global one at start-up or after a localization jump."""
        if self.idx is not None:
            cand = (self.idx + np.arange(-self.window, self.window + 1)) % self.n
            d2 = ((self.xy[cand] - (x, y)) ** 2).sum(axis=1)
            if d2.min() <= self.max_window_dist**2:
                self.idx = int(cand[d2.argmin()])
                return self.idx
        self.idx = int((((self.xy - (x, y)) ** 2).sum(axis=1)).argmin())
        return self.idx

    def lookahead(self, x, y, yaw, n_points):
        idx = self.nearest(x, y)
        fut = (idx + np.arange(1, n_points + 1)) % self.n
        rel = self.xy[fut] - (x, y)
        c, s = np.cos(yaw), np.sin(yaw)
        return np.stack(
            [rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c, self.d_left[fut], self.d_right[fut]], axis=1
        ).astype(np.float32)


class HistoryBuffer:
    """Rolling window of [vel, yaw_rate, vel_cmd, steer_cmd] rows, newest last, zero-initialised."""

    def __init__(self, length):
        self.buf = torch.zeros(length, HISTORY_DIM)

    def push(self, vel, yaw_rate, vel_cmd, steer_cmd):
        self.buf = torch.cat([self.buf[1:], torch.tensor([[vel, yaw_rate, vel_cmd, steer_cmd]])])
        return self.buf


def tracker_to_map(raceline, s, d, vs, vd):
    """Positions (n, 2) and ground velocities (n, 2) in the map frame of what the tracker reports along the raceline.

    `raceline` is the tracker's `FrenetConverter`. `vs` is the rate of `s`, so beside the line in a corner the car moves
    at (1 - curvature * d) times that.
    """
    s, d = np.asarray(s, dtype=np.float64) % raceline.raceline_length, np.asarray(d, dtype=np.float64)
    first = np.stack([raceline.spline_x(s, 1), raceline.spline_y(s, 1)], axis=1)
    second = np.stack([raceline.spline_x(s, 2), raceline.spline_y(s, 2)], axis=1)
    norm = np.linalg.norm(first, axis=1)
    curvature = (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / norm**3
    tangent = first / norm[:, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    along = np.asarray(vs) * (1.0 - curvature * d)
    position = np.stack([raceline.spline_x(s), raceline.spline_y(s)], axis=1) + d[:, None] * normal
    return position, along[:, None] * tangent + np.asarray(vd)[:, None] * normal


class ObstacleObserver:
    """The tracker's obstacles as the policy saw them in training; mirrors `f1tenth_sim.obstacles.ObstacleSensor`.

    The slots hold the nearest obstacles along the centerline, those behind the car (within `view_behind`) first, as
    (x, y in the car's frame, size, vs, vd, 1); empty slots are zero. The tracker's s, d and speeds are along the raceline
    of `/global_waypoints`; the policy's vs and vd are along the centerline in the driving direction.
    """

    def __init__(self, view, centerline, raceline):
        self.view = view
        self.centerline = centerline
        self.raceline = raceline

    def observe(self, obstacles, x, y, yaw):
        """(slots, 6) for `obstacles`, rows of (s, d, size, vs, vd) from the tracker, and the car's CoG pose in the map."""
        slots = np.zeros((self.view.slots, OBSTACLE_DIM), dtype=np.float32)
        obstacles = np.asarray(obstacles, dtype=np.float64).reshape(-1, 5)
        obstacles = obstacles[np.isfinite(obstacles).all(axis=1)]
        if not len(obstacles):
            return slots
        line = self.centerline
        position, velocity = tracker_to_map(self.raceline, *obstacles[:, [0, 1, 3, 4]].T)
        nearest = ((position[:, None, :] - line.xy[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        ahead = (line.s[nearest] - line.s[line.nearest(x, y)] + 0.5 * line.length) % line.length - 0.5 * line.length

        rel = position - (x, y)
        c, s = np.cos(yaw), np.sin(yaw)
        forward, left = rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c
        tangent = line.tangent[nearest]
        features = np.stack([
            forward, left, np.maximum(obstacles[:, 2], 0.0),
            (velocity * tangent).sum(axis=1), velocity[:, 1] * tangent[:, 0] - velocity[:, 0] * tangent[:, 1],
            np.ones(len(obstacles))], axis=1)
        visible = (ahead >= -self.view.view_behind) & (ahead <= self.view.view_distance)
        if self.view.fov < 2.0 * np.pi:
            visible &= np.abs(np.arctan2(left, forward)) <= 0.5 * self.view.fov
        order = np.argsort(ahead[visible], kind='stable')[:self.view.slots]
        slots[:len(order)] = features[visible][order]
        return slots
