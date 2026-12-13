"""The car's side of the critic's TD learning: the stream it builds from control cycles (a stub planner), and one run of
the real C++ AC4MPC through ``MPC_Controller`` with recording and online learning on."""

import logging
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
progress_mpc = pytest.importorskip("progress_mpc")
critic_td = pytest.importorskip("progress_mpc.critic_td")

from torch import nn  # noqa: E402

from controller.mpc.critic_learning import CriticLearning  # noqa: E402
from controller.mpc.mpc_controller import MPC_Controller, track_geometry  # noqa: E402

N_WAYPOINTS, HISTORY, CONTROL_DT = 10, 4, 0.05  # the export's rate (20 Hz)
REWARD = [1.0, 3.0, 0.2, 20.0, 0.0, 0.0, 0.0, 0.0]  # progress, wall (weight, margin), crash, smoothness weights


class TinyPolicy(nn.Module):
    """A random actor-critic with the exporter's layout and names, and its `reward` buffer."""

    def __init__(self):
        super().__init__()
        self.waypoint_encoder = nn.Sequential(nn.Flatten(), nn.Linear(N_WAYPOINTS * 4, 8), nn.Tanh())
        self.history_encoder = nn.Sequential(nn.Flatten(), nn.Linear(HISTORY * 4, 8), nn.Tanh())
        features = 2 + 2 + 8 + 8
        self.policy_mlp = nn.Sequential(nn.Linear(features, 16), nn.Tanh())
        self.action_net = nn.Linear(16, 2)
        self.value_mlp = nn.Sequential(nn.Linear(features, 16), nn.Tanh())
        self.value_net = nn.Linear(16, 1)
        self.register_buffer("action_scale", torch.tensor([4.0, 0.3], dtype=torch.float64))
        self.register_buffer("action_bias", torch.tensor([4.0, 0.0], dtype=torch.float64))
        meta = [N_WAYPOINTS, HISTORY, CONTROL_DT, 0.95, 1.0, 4.0, 0.3, 4.0, 0.0]
        self.register_buffer("meta", torch.tensor(meta, dtype=torch.float64))
        self.register_buffer("reward", torch.tensor(REWARD, dtype=torch.float64))

    def _features(self, scalars, waypoints, history):
        previous = (history[:, -1, 2:4] - self.action_bias) / self.action_scale
        return torch.cat([scalars, previous, self.waypoint_encoder(waypoints), self.history_encoder(history)], dim=-1)

    def act(self, scalars, waypoints, history):
        return self.action_net(self.policy_mlp(self._features(scalars, waypoints, history)))

    def value(self, scalars, waypoints, history):
        return self.value_net(self.value_mlp(self._features(scalars, waypoints, history)))

    def forward(self, scalars, waypoints, history):
        return self.act(scalars, waypoints, history)


@pytest.fixture(scope="module")
def policy(tmp_path_factory):
    torch.manual_seed(0)
    module = TinyPolicy().double().eval()
    example = (
        torch.zeros(1, 2, dtype=torch.float64),
        torch.zeros(1, N_WAYPOINTS, 4, dtype=torch.float64),
        torch.zeros(1, HISTORY, 4, dtype=torch.float64),
    )
    traced = torch.jit.trace_module(module, {"act": example, "value": example, "forward": example}, strict=False)
    path = tmp_path_factory.mktemp("policy") / "policy.ts"
    traced.save(str(path))
    return str(path)


def circle(n=200, r=8.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)


class StubPlanner:
    """What `CriticLearning` reads of the planner: the car's arc length, the track length, the observation."""

    clearance_margin = 0.2  # CoG clearance: a 0.1 m collision circle and the 0.1 m track margin
    track_length = 50.0

    def __init__(self):
        self.s = 0.0
        self.set = []

    @property
    def plan_frenet(self):
        return np.array([[self.s, 0.0]])

    @property
    def observation(self):
        rng = np.random.default_rng(int(self.s * 100))
        return rng.normal(size=2), rng.normal(size=(N_WAYPOINTS, 4)), rng.normal(size=(HISTORY, 4))

    def set_policy_parameters(self, values):
        self.set.append(values)


def wall_at(distance):
    return lambda points: np.full(len(points), distance)


def learning(tmp_path, policy, distance=1.0, mode="both", **config):
    cfg = {"warmup": 1000, "max_updates_per_second": 1.0, **config}
    return CriticLearning(StubPlanner(), policy, wall_at(distance), mode=mode, record_dir=tmp_path / "rec",
                          learner_config=cfg)


def test_the_stream_carries_the_rewards_of_the_previous_command(tmp_path, policy):
    cl = learning(tmp_path, policy, n_step=1)
    try:
        for k in range(4):
            cl.planner.s = 0.1 * k
            cl.after_plan(0.0, 0.0, 0.0, 1.0)
        assert cl.pushes == 4 and cl.learner.transitions == 3
        # Progress 0.1 m per cycle, the wall 0.9 m from the circle (past the 0.2 m margin): a reward of 0.1 each.
        assert [float(r) for r in cl.learner.buffer.ret[:3]] == pytest.approx([0.1] * 3)
    finally:
        cl.close()


def test_touching_the_wall_terminates_and_the_stream_restarts_after(tmp_path, policy):
    cl = learning(tmp_path, policy, n_step=2, distance=1.0)
    try:
        for k in range(3):
            cl.planner.s = 0.1 * k
            cl.after_plan(0.0, 0.0, 0.0, 1.0)
        cl._wall_distance = wall_at(0.05)  # inside the 0.1 m collision circle
        cl.planner.s = 0.3
        cl.after_plan(0.0, 0.0, 0.0, 1.0)
        assert cl.terminations == 1 and cl.learner._last_obs is None
        assert 20.0 < -min(float(cl.learner.buffer.ret[i]) for i in range(cl.learner.buffer.size))  # the crash penalty
        n_after = cl.learner.transitions
        cl.after_plan(0.0, 0.0, 0.0, 0.0)  # still touching: nothing is recorded and nothing terminates twice
        assert cl.learner.transitions == n_after and cl.terminations == 1
        cl._wall_distance = wall_at(1.0)
        cl.after_plan(0.0, 0.0, 0.0, 1.0)  # clear: a new stream starts with no reward
        assert cl.learner._last_obs is not None and cl.learner.transitions == n_after
    finally:
        cl.close()


def test_an_interruption_cuts_the_stream(tmp_path, policy):
    cl = learning(tmp_path, policy, n_step=5)
    try:
        for k in range(3):
            cl.planner.s = 0.1 * k
            cl.after_plan(0.0, 0.0, 0.0, 1.0)
        cl.interrupted()
        assert cl.learner.transitions == 2 and cl.learner._last_obs is None  # the pending steps bootstrap and flush
        cl.interrupted()  # nothing running: no second cut
        cl.planner.s = 5.0
        cl.after_plan(0.0, 0.0, 0.0, 1.0)  # the first cycle after: an observation, no reward from before the cut
        assert cl.learner.transitions == 2
    finally:
        cl.close()


def test_the_lap_wraps_in_the_progress(tmp_path, policy):
    cl = learning(tmp_path, policy, n_step=1)
    try:
        cl.planner.s = 49.95
        cl.after_plan(0.0, 0.0, 0.0, 1.0)
        cl.planner.s = 0.05  # across the start line: 0.1 m, not -49.9 m
        cl.after_plan(0.0, 0.0, 0.0, 1.0)
        assert float(cl.learner.buffer.ret[0]) == pytest.approx(0.1)
    finally:
        cl.close()


def test_recording_replays_into_a_learner_and_online_snapshots_reach_the_planner(tmp_path, policy):
    cl = learning(tmp_path, policy, n_step=2, warmup=16, batch_size=16, max_updates_per_second=500.0,
                  push_interval_seconds=0.0, lr=1e-2)
    for k in range(120):
        cl.planner.s = 0.1 * k
        cl.after_plan(0.0, 0.0, 0.0, 1.0)
        time.sleep(0.002)
    deadline = time.monotonic() + 5.0
    while not cl.planner.set and time.monotonic() < deadline:
        cl.planner.s += 0.1
        cl.after_plan(0.0, 0.0, 0.0, 1.0)
        time.sleep(0.01)
    cl.close()
    assert cl.learner.updates > 0 and cl.planner.set, "the trainer's snapshot must reach the planner"
    assert set(cl.planner.set[0]) == set(cl.learner.params)
    assert (tmp_path / "rec" / "critic_td.ts").exists()
    again = critic_td.CriticLearner(policy, critic_td.CriticTDConfig(n_step=2))
    assert critic_td.replay(tmp_path / "rec" / "stream", again) > 100 and again.transitions > 100
    d = cl.diagnostics()
    assert d["td_updates"] == cl.learner.updates and d["td_rolled_back"] == 0.0
    assert d["td_error_ratio"] == pytest.approx(d["td_error_ema"] / d["td_error_exported_ema"])  # learned / exported


def test_a_policy_without_reward_weights_is_refused(tmp_path):
    module = nn.Linear(2, 2)
    torch.jit.script(module).save(str(tmp_path / "old.ts"))
    with pytest.raises(Exception):  # no meta, no reward: the export is too old
        CriticLearning(StubPlanner(), str(tmp_path / "old.ts"), wall_at(1.0), record_dir=tmp_path / "rec")


def test_the_controller_runs_the_real_ac4mpc_with_recording_and_online_learning(tmp_path, policy):
    if getattr(progress_mpc, "Ac4Mpc", None) is None:
        pytest.skip("progress_mpc was built without AC4MPC")
    planner = progress_mpc.Ac4Mpc(policy, mode="full")
    controller = MPC_Controller("ccw", logging.getLogger("test"), planner=planner)
    controller.set_centerline(circle(), np.full(200, 1.0), np.full(200, 1.0))
    controller.configure_critic_learning(
        policy, mode="both", record_dir=str(tmp_path / "learn"),
        learner_config={"warmup": 20, "batch_size": 16, "n_step": 4, "max_updates_per_second": 200.0,
                        "push_interval_seconds": 0.01, "lr": 1e-3, "rollback_factor": 0.0})
    assert controller.learning is not None
    r, speed = 8.0, 1.5
    for k in range(150):  # the car circles at 1.5 m/s; the commands do not matter here
        a = k * CONTROL_DT * speed / r
        x, y, yaw = r * np.cos(a), r * np.sin(a), a + np.pi / 2
        controller.main_loop(x, y, yaw, speed, 0.0, speed / r)
        controller.report_applied(0.0, speed)
        time.sleep(0.003)
    d = controller.diagnostics()
    assert d["td_pushes"] == 150 and d["td_transitions"] >= 140 and d["td_rolled_back"] == 0.0
    assert d["failures"] == 0
    controller.reset()  # a reset cuts the stream
    controller.shutdown()
    assert (tmp_path / "learn" / "stream").exists() and list((tmp_path / "learn" / "stream").glob("chunk_*.npz"))
    assert controller.learning.learner.updates > 0 and (tmp_path / "learn" / "critic_td.ts").exists()


def test_learning_needs_the_ac4mpc_planner():
    controller = MPC_Controller("ccw", logging.getLogger("test"), planner=type("P", (), {
        "horizon": 40, "control_dt": 0.05, "speed_max": 8.0, "steer_max": 0.3})())
    with pytest.raises(RuntimeError, match="AC4MPC"):
        controller.configure_critic_learning("policy.ts")


def test_track_geometry_is_what_the_wall_distance_uses():
    wall_distance, _ = track_geometry(circle(), np.full(200, 1.0), np.full(200, 1.0))
    assert wall_distance([[8.0, 0.0]])[0] == pytest.approx(1.0, abs=0.02)
    assert wall_distance([[8.95, 0.0]])[0] == pytest.approx(0.05, abs=0.02)
