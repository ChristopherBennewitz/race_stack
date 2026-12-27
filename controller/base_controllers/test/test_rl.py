"""Tests for the ROS-free parts of the RL controller (skipped when PyTorch is not installed)."""

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from controller.rl.observation import Centerline, HistoryBuffer, ObstacleObserver, pose_in_frame
from controller.rl.policy import ObstacleView, Policy, PolicyShape, load_policy, obstacle_view

ENC = {'hidden': [8], 'embed_dim': 4, 'conv': True, 'conv_channels': 3, 'kernel_size': 5}
MODEL_CFG = {'mode': 'history', 'pi_layers': [16], 'waypoint': ENC, 'history': ENC}


def circle(n=200, r=5.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)


def test_lookahead_is_in_body_frame():
    c = Centerline(circle(), np.full(200, 1.0), np.full(200, 2.0))
    wp = c.lookahead(5.0, 0.0, np.pi / 2, 3)  # at angle 0, heading along the ccw tangent
    assert c.idx == 0
    assert wp.shape == (3, 4)
    assert wp[0, 0] > 0 and abs(wp[0, 1]) < 0.2  # next point is ahead, not to the side
    assert (wp[:, 2] == 1.0).all() and (wp[:, 3] == 2.0).all()


def test_clockwise_centerline_is_reversed_and_widths_swapped():
    c = Centerline(circle()[::-1], np.full(200, 1.0), np.full(200, 2.0))
    wp = c.lookahead(5.0, 0.0, np.pi / 2, 3)
    assert wp[0, 0] > 0
    assert (wp[:, 2] == 2.0).all() and (wp[:, 3] == 1.0).all()


def test_nearest_recovers_from_a_jump():
    c = Centerline(circle(), np.ones(200), np.ones(200))
    c.nearest(5.0, 0.0)
    assert c.nearest(-5.0, 0.0) == 100


def test_history_newest_last():
    h = HistoryBuffer(3)
    h.push(1, 2, 3, 4)
    buf = h.push(5, 6, 7, 8)
    assert buf.shape == (3, 4)
    assert buf[-1].tolist() == [5, 6, 7, 8] and buf[0].tolist() == [0, 0, 0, 0]


def test_policy_output_stays_in_action_bounds():
    policy = Policy(PolicyShape(10, 6, 40.0), MODEL_CFG, [0.0, -0.3], [4.0, 0.3])
    for p in policy.parameters():
        torch.nn.init.normal_(p, std=3.0)
    vel_cmd, steer_cmd = policy(3.0, 0.2, torch.randn(10, 4), torch.randn(6, 4)).tolist()
    assert -1e-6 <= vel_cmd <= 4.0 + 1e-6 and abs(steer_cmd) <= 0.3 + 1e-6


def test_privileged_checkpoint_is_rejected():
    with pytest.raises(ValueError):
        Policy(PolicyShape(10, 6, 40.0), {**MODEL_CFG, 'mode': 'privileged'}, [0, -1], [1, 1])


def test_clockwise_direction_keeps_a_clockwise_centerline():
    cw = circle()[::-1]
    c = Centerline(cw, np.full(200, 1.0), np.full(200, 2.0), direction='cw')
    wp = c.lookahead(5.0, 0.0, -np.pi / 2, 3)  # at angle 0, heading along the cw tangent
    assert wp[0, 0] > 0 and abs(wp[0, 1]) < 0.2
    assert (wp[:, 2] == 1.0).all() and (wp[:, 3] == 2.0).all()  # not reversed, widths not swapped


def test_a_counter_clockwise_centerline_is_reversed_for_cw():
    c = Centerline(circle(), np.full(200, 1.0), np.full(200, 2.0), direction='cw')
    wp = c.lookahead(5.0, 0.0, -np.pi / 2, 3)
    assert wp[0, 0] > 0
    assert (wp[:, 2] == 2.0).all() and (wp[:, 3] == 1.0).all()


def test_invalid_direction_is_rejected():
    with pytest.raises(ValueError):
        Centerline(circle(), np.ones(200), np.ones(200), direction='left')


def test_checkpoint_round_trips_with_weights_only_loading(tmp_path):
    policy = Policy(PolicyShape(10, 6, 40.0), MODEL_CFG, [0.0, -0.3], [4.0, 0.3])
    path = tmp_path / 'ckpt.pt'
    torch.save(
        {
            'model': policy.state_dict(),
            'config': {'env': {'n_waypoints': 10, 'history_len': 6, 'control_hz': 40}, 'model': MODEL_CFG},
            'action_bounds': {'low': [0.0, -0.3], 'high': [4.0, 0.3]},
        },
        path,
    )
    loaded = load_policy(str(path))
    wp, hist = torch.randn(10, 4), torch.randn(6, 4)
    assert torch.allclose(policy(2.0, 0.1, wp, hist), loaded(2.0, 0.1, wp, hist), atol=1e-6)
    assert loaded.shape.control_hz == 40.0


def test_pose_in_frame_moves_an_odom_pose_onto_the_map_centerline():
    # odom sits at (5, 0) in the map, turned a quarter turn; the car is 1 m ahead of the odom origin
    x, y, yaw = pose_in_frame(1.0, 0.0, 0.0, 5.0, 0.0, np.pi / 2)
    assert (x, y) == pytest.approx((5.0, 1.0))
    assert yaw == pytest.approx(np.pi / 2)


def test_pose_in_frame_with_an_identity_frame_changes_nothing():
    assert pose_in_frame(2.0, -1.0, 0.3, 0.0, 0.0, 0.0) == pytest.approx((2.0, -1.0, 0.3))


def test_a_pose_in_odom_reaches_the_policy_in_map_coordinates():
    c = Centerline(circle(), np.full(200, 1.0), np.full(200, 2.0))
    # in odom the car is at the origin heading +x; the odom frame is the map point (5, 0) turned a quarter turn
    x, y, yaw = pose_in_frame(0.0, 0.0, 0.0, 5.0, 0.0, np.pi / 2)
    assert c.nearest(x, y) == 0
    wp = c.lookahead(x, y, yaw, 3)
    assert wp[0, 0] > 0 and abs(wp[0, 1]) < 0.2


# ---- obstacles (a policy trained with obstacles or opponents)

class CircleRaceline:
    """A counter-clockwise circle with the interface of the tracker's `FrenetConverter`."""

    def __init__(self, r=5.0):
        self.r, self.raceline_length = r, 2 * np.pi * r

    def spline_x(self, s, order=0):
        a, r = np.asarray(s) / self.r, self.r
        return (r * np.cos(a), -np.sin(a), -np.cos(a) / r)[order]

    def spline_y(self, s, order=0):
        a, r = np.asarray(s) / self.r, self.r
        return (r * np.sin(a), np.cos(a), -np.sin(a) / r)[order]


VIEW = ObstacleView(slots=3, view_distance=8.0, view_behind=0.5, fov=2 * np.pi)


def observer(direction='ccw', view=VIEW, r=5.0, raceline_r=5.0):
    centerline = Centerline(circle(2000, r), np.ones(2000), np.ones(2000), direction=direction)
    return ObstacleObserver(view, centerline, CircleRaceline(raceline_r))


def test_an_obstacle_ahead_is_in_the_cars_frame():
    s = 5.0 * np.pi / 6  # 30 degrees further
    slots = observer().observe([(s, 0.5, 0.4, 2.0, 0.3)], 5.0, 0.0, np.pi / 2)
    assert slots.shape == (3, 6) and slots.dtype == np.float32
    forward, left = 4.5 * np.sin(np.pi / 6), 5.0 - 4.5 * np.cos(np.pi / 6)  # d > 0 is to the left: inside, 4.5 m out
    # vs is the rate of s on the 5 m line; on the 4.5 m circle the car itself moves at 0.9 of it
    assert slots[0] == pytest.approx([forward, left, 0.4, 1.8, 0.3, 1.0], abs=0.01)
    assert not slots[1:].any()


def test_clockwise_driving_turns_the_trackers_speeds_around():
    s = -5.0 * np.pi / 6  # behind on the counter-clockwise raceline, ahead of a car driving clockwise
    slots = observer('cw').observe([(s, 0.0, 0.4, -2.0, 0.3)], 5.0, 0.0, -np.pi / 2)
    assert slots[0, 0] > 2.0
    assert slots[0, 3:5] == pytest.approx([2.0, -0.3], abs=0.01)


def test_the_raceline_and_the_centerline_may_differ():
    slots = observer(raceline_r=4.0).observe([(4.0 * np.pi / 6, -1.0, 0.4, 0.0, 0.0)], 5.0, 0.0, np.pi / 2)
    assert slots[0, :2] == pytest.approx([2.5, 5.0 - 5.0 * np.cos(np.pi / 6)], abs=0.01)


def test_the_nearest_obstacles_in_view_fill_the_slots():
    def at(metres):
        return (metres, 0.0, metres, 0.0, 0.0)  # the size tells them apart

    slots = observer().observe([at(6), at(1), at(9), at(-0.3), at(-1), at(3)], 5.0, 0.0, np.pi / 2)
    assert slots[:, 2] == pytest.approx([0.0, 1.0, 3.0])  # -0.3 m: behind within view_behind, its size clamped at 0
    assert slots[0, 0] < 0
    assert (slots[:, 5] == 1.0).all()


def test_obstacles_outside_the_field_of_view_are_not_seen():
    view = ObstacleView(slots=3, view_distance=8.0, view_behind=2.0, fov=np.radians(270))
    row = [(-1.0, 0.0, 0.4, 0.0, 0.0)]
    assert observer().observe([(-0.4, 0.0, 0.4, 0.0, 0.0)], 5.0, 0.0, np.pi / 2)[0, 5] == 1.0
    assert not observer(view=view).observe(row, 5.0, 0.0, np.pi / 2).any()


def test_no_obstacles_and_broken_ones_leave_the_slots_empty():
    assert not observer().observe([], 5.0, 0.0, np.pi / 2).any()
    assert not observer().observe([(float('nan'), 0.0, 0.4, 0.0, 0.0)], 5.0, 0.0, np.pi / 2).any()


OBSTACLE_CFG = {**MODEL_CFG, 'obstacle': {**ENC, 'conv': False}}


def test_the_view_comes_from_the_checkpoints_config():
    sensor = {'slots': 3, 'view_distance': 8.0, 'view_behind': 0.5, 'fov_deg': 270.0}
    seen = obstacle_view({'obstacles': {'count_max': 0, 'sensor': sensor}, 'opponents': {'enabled': True}})
    assert seen == ObstacleView(3, 8.0, 0.5, pytest.approx(np.radians(270)))
    assert obstacle_view({'obstacles': {'count_max': 2, 'sensor': sensor}}) is not None
    assert obstacle_view({'obstacles': {'count_max': 0, 'sensor': sensor}, 'opponents': {'enabled': False}}) is None
    assert obstacle_view({}) is None  # from before obstacles


def test_a_policy_gets_obstacles_exactly_if_it_observes_them():
    blind = Policy(PolicyShape(10, 6, 40.0), MODEL_CFG, [0.0, -0.3], [4.0, 0.3])
    seeing = Policy(PolicyShape(10, 6, 40.0, VIEW), OBSTACLE_CFG, [0.0, -0.3], [4.0, 0.3])
    inputs = (2.0, 0.1, torch.randn(10, 4), torch.randn(6, 4))
    assert seeing(*inputs, torch.randn(3, 6)).shape == (2,)
    with pytest.raises(ValueError):
        seeing(*inputs)
    with pytest.raises(ValueError):
        blind(*inputs, torch.randn(3, 6))
