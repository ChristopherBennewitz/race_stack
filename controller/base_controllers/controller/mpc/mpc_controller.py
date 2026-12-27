import math
import time

import numpy as np

from controller.mpc.recovery import Recovery, RecoveryConfig


MAX_ODOM_AGE_MS = 50.0  # older odometry than this makes the MPC plan from where the car was, not is
SOLVE_SMOOTHING = 0.2  # weight of the newest solve in the smoothed solve time that sets the compute lag
STANDSTILL_SPEED = 0.05  # m/s: a command below this means stop, and is not lifted to `min_speed`


def lift_speed(speed, min_speed):
    """A speed command between stopping and `min_speed` raised to `min_speed`.

    The motor does not turn below about 0.24 m/s (NUC6, 2026-12-10/11), while the estimate then reports roughly the
    commanded speed: the MPC believes the car creeps and keeps it standing for seconds in front of a tight corner.
    """
    return min_speed if STANDSTILL_SPEED < speed < min_speed else speed


def signed_area(xy):
    return 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def oriented_centerline(xy, d_left, d_right, direction):
    """The centerline ordered in the driving direction ('ccw' / 'cw'); reversing swaps the left and right widths."""
    if direction not in ('ccw', 'cw'):
        raise ValueError("direction must be 'ccw' or 'cw'")
    xy = np.asarray(xy, dtype=np.float64)
    d_left = np.asarray(d_left, dtype=np.float64)
    d_right = np.asarray(d_right, dtype=np.float64)
    if (signed_area(xy) > 0.0) != (direction == 'ccw'):
        xy, d_left, d_right = xy[::-1].copy(), d_right[::-1].copy(), d_left[::-1].copy()
    return xy, d_left, d_right


def base_link_to_cog(x, y, yaw, vy, yaw_rate, l_r):
    """Moves a base_link (rear axle) pose and sideways velocity to the centre of gravity, ahead by `l_r`."""
    return x + l_r * np.cos(yaw), y + l_r * np.sin(yaw), vy + l_r * yaw_rate


def extrapolate_state(x, y, yaw, vx, vy, yaw_rate, dt):
    """The pose `dt` seconds later at constant body-frame velocity and yaw rate (the velocities stay as they are).

    The MPC plans from the state it is given as if it were the state when the command starts to act. What it is given is
    older than that (the estimator's lag, the message age, the solve), so it is moved forward by that time. The position
    integrates the velocity along the heading at the middle of the interval, which is exact to second order in `dt`.
    """
    heading = yaw + 0.5 * yaw_rate * dt
    c, s = np.cos(heading), np.sin(heading)
    return x + (vx * c - vy * s) * dt, y + (vx * s + vy * c) * dt, yaw + yaw_rate * dt


def track_geometry(xy, d_left, d_right):
    """``(wall_distance, heading)`` of a closed centerline in driving direction with its half-widths to the left and right.

    ``wall_distance(points)`` is the distance of each (N, 2) point to the nearer wall, negative outside the track, from the
    lateral offset to the nearest centerline point. ``heading(x, y)`` is the direction of the track there.
    """
    xy = np.asarray(xy, dtype=np.float64)
    d_left, d_right = np.asarray(d_left, dtype=np.float64), np.asarray(d_right, dtype=np.float64)
    tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    left_normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)

    def nearest(points):
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        return points, ((points[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)

    def wall_distance(points):
        points, index = nearest(points)
        offset = ((points - xy[index]) * left_normal[index]).sum(axis=1)
        return np.minimum(d_left[index] - offset, d_right[index] + offset)

    def heading(x, y):
        _, index = nearest([[x, y]])
        return math.atan2(tangent[index[0], 1], tangent[index[0], 0])

    return wall_distance, heading


def track_envelope(xy, d_left, d_right, clearance):
    """The region the MPC keeps the centre of gravity in: the track narrowed by `clearance` on both sides.

    `xy` is the closed centerline in driving direction with the track half-widths to its left and right (what
    `oriented_centerline` returns). Returns the left and right edge points, each (n, 2), in the same order.
    """
    xy = np.asarray(xy, dtype=np.float64)
    tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    left_normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    left = xy + left_normal * (np.asarray(d_left, dtype=np.float64) - clearance)[:, None]
    right = xy - left_normal * (np.asarray(d_right, dtype=np.float64) - clearance)[:, None]
    return left, right


def make_ac4mpc(policy, mode='full', value_weight=0.2, reinit_period=5, eval_correction=0.0, eval_rollout=0,
                threads=True, torch_threads=1, track_spacing=0.1, reseed_from_previous=False, rti_iterations=1):
    """The C++ AC4MPC (actor and critic guided progress MPC) for `MPC_Controller`'s `planner`.

    `policy` is the TorchScript module the sim repo's ``scripts/export_policy.py`` writes from a PPO checkpoint; it must
    have been trained at the control rate the MPC was exported for. See ``progress_mpc/README.md`` for the modes.
    """
    try:
        from progress_mpc import Ac4Mpc
    except ImportError as e:
        raise RuntimeError("AC4MPC mode needs the progress_mpc package built with libtorch and generated_ac4mpc/ "
                           "(see progress_mpc/README.md)") from e
    if Ac4Mpc is None:
        raise RuntimeError("progress_mpc was built without AC4MPC: it needs libtorch and generated_ac4mpc/ "
                           "(see progress_mpc/README.md)")
    return Ac4Mpc(policy, mode=mode, value_weight=value_weight, reinit_period=reinit_period,
                  eval_correction=eval_correction, eval_rollout=eval_rollout, threads=threads,
                  torch_threads=torch_threads, track_spacing=track_spacing,
                  reseed_from_previous=reseed_from_previous, rti_iterations=rti_iterations)


def check_solver_car(planner, racecar_version):
    """Raises unless `planner` was exported for `racecar_version`; returns the line to log.

    The car's model and limits are compiled into the solver (mpc_core/generated/<car>/, picked from RACECAR_VERSION at
    build time), so another car's solver would drive with the wrong steering, delays and limits. The race_stack
    simulator (SIM) takes whichever was built.
    """
    car = getattr(planner, 'car', None)
    if car is None:
        raise RuntimeError("the progress_mpc build predates per-car solvers: update the submodule and rebuild it")
    if racecar_version != 'SIM' and car != racecar_version:
        raise RuntimeError(f"the MPC solver was exported for {car}, this car is {racecar_version}: rebuild progress_mpc "
                           "with --cmake-clean-cache (it picks RACECAR_VERSION's solver at configure time), or export "
                           f"one for {racecar_version} (mpc_core/scripts/export_*.py --car {racecar_version})")
    return f"MPC solver of {car}"


class MPC_Controller:
    """Runs the C++ progress MPC (no ROS). Driven by the controller manager at the MPC's control rate.

    Inputs: the track centerline with widths (set once) and the car state from the EKF in the map frame.
    Output: speed + steering angle for the actuation manager, which rate-limits them as the MPC assumed.

    `planner` is the solver to drive instead of the plain progress MPC: any object with its interface, in practice
    `progress_mpc.Ac4Mpc` (see `make_ac4mpc`), whose plan, command and diagnostics the rest of this class treats alike.
    """

    def __init__(self, direction, logger, track_spacing=0.1, clock=time.monotonic, planner=None, rti_iterations=1,
                 min_speed=0.0):
        if planner is None:
            try:
                from progress_mpc import ProgressMpc
            except ImportError as e:
                raise RuntimeError("MPC mode needs the progress_mpc package (it builds against acados; "
                                   "see progress_mpc/README.md)") from e
            planner = ProgressMpc(track_spacing, rti_iterations=rti_iterations)
        self.mpc = planner
        self.direction = direction
        self.min_speed = min_speed  # smallest speed command that moves the car (`lift_speed`), m/s
        self.last_cmd = None
        self.track = None  # the oriented centerline and widths handed to the solver
        self.raceline = None  # its points and published speeds, in driving direction
        self.raceline_speed_scale = 1.0
        self._corner_limits = None  # what the model holds in corners (`speed_profile.corner_limits`), until it changes
        self.logger = logger
        self.clock = clock
        self.resets = 0
        self.jump_resets = 0
        self.solved_status = 'not solved'
        self.failures = 0
        self.lateral_error = float('nan')
        self._failures_reported = 0
        self._solve_seconds = None  # smoothed duration of the last solves, None until one has been timed
        self.delay_predictor = None  # `use_model_delay_prediction`; None: constant velocity
        self.recovery = None  # the multi-point turn for a car that stopped inside the track margin, if configured
        self._recovery_settings = None
        self.learning = None  # the critic's recording / online learning (`configure_critic_learning`), AC4MPC only
        self._learning_settings = None
        self.residual = None  # the model residual's learner and its samples (`configure_residual_learning`)
        self._drive_with_residual = False
        self._expected = None  # where the plan said the car would be one control period after the last solve, and when
        self._last_call = None
        self._window = self._empty_window()
        logger.info(f"{'AC4MPC' if hasattr(self.mpc, 'candidate_wins') else 'Progress MPC'}: "
                    f"horizon {self.mpc.horizon} stages, first {self.mpc.control_dt} s, "
                    f"{getattr(self.mpc, 'horizon_seconds', self.mpc.horizon * self.mpc.control_dt):.2f} s ahead, "
                    f"speed <= {self.mpc.speed_max} m/s, steer <= {self.mpc.steer_max} rad")

    @property
    def cog_offset(self):
        """CoG to base_link (rear axle) distance, the car the MPC was exported for."""
        return self.mpc.cog_offset

    @property
    def control_hz(self):
        return 1.0 / self.mpc.control_dt

    @property
    def has_track(self):
        return self.mpc.has_track

    def set_centerline(self, xy, d_left, d_right):
        xy, d_left, d_right = oriented_centerline(xy, d_left, d_right, self.direction)
        self.mpc.set_track(xy, d_left, d_right)
        self.track = (xy, d_left, d_right)
        self.last_cmd = None
        self._hand_over_raceline()
        self._build_recovery()
        self._build_learning()

    def set_raceline(self, xy, speeds):
        """The race stack's raceline and its published speeds; again while driving when the sector scaling changes.

        Driven the other way round it is reversed. The solver gets the speeds the car's model holds along it
        (`raceline_speed_scale` times), and the published ones where those are lower: the planner's own profile is for
        more grip than the car has, but the sector tuner can still slow a sector down.
        """
        xy, speeds, _ = oriented_centerline(xy, speeds, speeds, self.direction)
        self.raceline = (xy, speeds)
        self._hand_over_raceline()

    def set_raceline_speed_scale(self, scale):
        if not (math.isfinite(scale) and scale > 0.0):
            raise ValueError("the raceline speed scale must be positive")
        self.raceline_speed_scale = scale
        self._hand_over_raceline()

    def _hand_over_raceline(self):
        """Gives the solver the raceline once it has a track. One it refuses (off the track) is only reported: the MPC does
        not need it unless its weights follow it (`missing`)."""
        if self.raceline is None or not self.has_track or not hasattr(self.mpc, 'set_raceline'):
            return
        xy, speeds = self.raceline
        try:
            if hasattr(self.mpc, 'model_step'):  # not AC4MPC, which does not follow the raceline
                from progress_mpc.speed_profile import corner_limits, model_speeds

                if self._corner_limits is None:
                    self._corner_limits = corner_limits(self.mpc)
                speeds = np.minimum(speeds, self.raceline_speed_scale * model_speeds(self.mpc, xy, self._corner_limits))
            self.mpc.set_raceline(xy, speeds)
        except ValueError as e:
            self.logger.warn(f"raceline not used: {e}")

    def missing(self):
        """What the MPC still waits for before it can drive: 'centerline', 'raceline' or None."""
        if not self.has_track:
            return 'centerline'
        weights = self.mpc.parameters if hasattr(self.mpc, 'set_raceline') else {}
        follows = weights.get('q_line', 0.0) > 0.0 or weights.get('q_speed', 0.0) > 0.0
        return 'raceline' if follows and not self.mpc.has_raceline else None

    def configure_critic_learning(self, policy, mode='record', record_dir='ac4mpc_learning', learner_config=None,
                                  logger=None):
        """Turns on the recording and/or online TD learning of AC4MPC's critic (see ``critic_learning.py``).

        ``policy`` is the exported TorchScript policy the planner runs (its stored reward weights define the reward),
        ``mode`` is ``record``, ``online`` or ``both``, ``record_dir`` where the stream and the learned critic go and
        ``learner_config`` a dict of ``progress_mpc.critic_td.CriticTDConfig`` fields. It needs the AC4MPC planner.
        """
        if not hasattr(self.mpc, 'observation'):
            raise RuntimeError("critic learning needs the AC4MPC planner (mode AC4MPC)")
        self._learning_settings = {'policy': policy, 'mode': mode, 'record_dir': record_dir,
                                   'learner_config': learner_config, 'logger': logger}
        self._build_learning()

    def _build_learning(self):
        if self._learning_settings is None or self.track is None:
            return
        if self.learning is not None:
            self.learning.close()
        from controller.mpc.critic_learning import CriticLearning
        wall_distance, _ = track_geometry(*self.track)
        self.learning = CriticLearning(self.mpc, wall_distance=wall_distance, clock=self.clock,
                                       **self._learning_settings)

    def _learn(self, x, y, steer, speed):
        """After a planner step: the critic's learning gets the observation and the reward of the last command."""
        if self.learning is not None:
            self.learning.after_plan(x, y, steer, speed)

    def configure_residual_learning(self, drive):
        """Learns the error of the MPC model's forward and yaw acceleration while driving (``progress_mpc.residual``).

        ``drive``: the MPC (and the delay prediction's model) gets the learned residual; else it is only learned and
        reported in ``diagnostics()``. Needs `measured_speed` and `measured_yaw_rate`, and `learn_residual` every cycle.
        """
        try:
            from progress_mpc.residual import ResidualLearner, ResidualStream
        except ImportError as e:
            raise RuntimeError("residual learning needs a progress_mpc with progress_mpc.residual: "
                               "update the submodule and rebuild") from e
        # The gyro and the wheel speed vibrate: average them over 40 ms, as in the replay the defaults come from.
        self.residual = ResidualStream(ResidualLearner(self.mpc), self.mpc, smoothing=0.02)
        self._drive_with_residual = drive

    def learn_residual(self, t, vy):
        """Once per cycle, after `report_applied`: learns from the periods the sensors have covered since the last one.

        ``t`` is when this cycle's command will start to act, on the clock of the measurements' stamps, and ``vy`` the
        sideways speed of the centre of gravity.
        """
        if self.residual is None:
            return
        self.residual.planned(t, vy, self.mpc.steer_estimate)
        if self.residual.learn() and self._drive_with_residual:
            predictor = self.delay_predictor
            self.residual.learner.apply(*(() if predictor is None or predictor.planner is self.mpc else (predictor.planner,)))

    def _interrupt_learning(self):
        """The planner did not drive the car: the learning streams are cut."""
        if self.residual is not None:
            self.residual.interrupted()
        if self.learning is not None:
            self.learning.interrupted()

    def shutdown(self):
        """Writes what the critic's learning has collected and stops its trainer."""
        if self.learning is not None:
            self.learning.close()

    def configure_recovery(self, wheelbase, steer_gain, radius=None, speed=0.4, clearance=0.06, steer_asymmetry=0.0):
        """Turns on the multi-point turn for a car that stands still inside the track margin (see ``recovery.py``).

        ``wheelbase`` and ``steer_gain`` (road-wheel angle per unit of steering command) are those of the car the MPC was
        exported for, ``steer_asymmetry`` its left/right split (left gain = steer_gain * (1 + a)); ``radius`` is the circle that stands for the car (default: the MPC's CoG clearance less its 0.1 m
        track margin), ``speed`` the speed in both gears and ``clearance`` how far from the walls the outline stays.
        """
        self._recovery_settings = {'wheelbase': wheelbase, 'steer_gain': steer_gain, 'radius': radius, 'speed': speed,
                                   'clearance': clearance, 'steer_asymmetry': steer_asymmetry}
        self._build_recovery()

    def _build_recovery(self):
        if self._recovery_settings is None or self.track is None:
            return
        settings = self._recovery_settings
        radius = settings['radius'] if settings['radius'] else max(self.mpc.clearance_margin - 0.1, 0.05)
        angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        config = RecoveryConfig(
            wheelbase=settings['wheelbase'], rear_to_cog=self.mpc.cog_offset,
            footprint=tuple((radius * math.cos(a), radius * math.sin(a)) for a in angles),
            steer_gain=settings['steer_gain'], steer_asymmetry=settings['steer_asymmetry'], max_steer=0.93 * self.mpc.steer_max, maneuver_speed=settings['speed'],
            clearance=settings['clearance'], handback_clearance=self.mpc.clearance_margin)
        self.recovery = Recovery(config, *track_geometry(*self.track))

    def envelope(self):
        """The (left, right) edges of the region the MPC keeps the centre of gravity in, or None before the track is set."""
        if self.track is None:
            return None
        return track_envelope(*self.track, self.mpc.clearance_margin)

    def reset(self):
        """Forgets the plan and the command history, e.g. after the state estimate was missing for a while."""
        if self.delay_predictor is not None:
            self.delay_predictor.reset()
        if self.recovery is not None:
            self.recovery.reset()
        self._interrupt_learning()
        if self.last_cmd is not None:
            self.mpc.reset()
            self.last_cmd = None
            self._expected = None
            self.resets += 1

    def estimate_jumped(self):
        """The state estimate stepped (its correction was set from a SLAM pose): the plan is in the old frame."""
        if self.last_cmd is not None:
            self.jump_resets += 1
        self.reset()

    def compute_lag(self, apply_lag, fallback):
        """Seconds from the state sample the MPC plans from to its command acting on the car.

        The smoothed duration of the last solves plus `apply_lag` (publishing the command and the actuation manager's
        next tick), at most one control period; `fallback` until a solve has been timed. The solve is what changes when the
        CPU is busy or the track is complicated (26 ms on average at one point, 6 ms now), so a fixed value goes wrong
        exactly when the state needs moving forward the most.
        """
        if self._solve_seconds is None:
            return fallback
        return min(apply_lag + self._solve_seconds, self.mpc.control_dt)

    def note_odom_age(self, seconds):
        """How old the odometry used for this cycle was."""
        self._window['odom_age'].append(seconds)

    def plan_xy(self):
        """The last plan's predicted centre-of-gravity positions in the map frame, (horizon + 1, 2)."""
        return np.asarray(self.mpc.plan_world)

    def report_applied(self, steer, speed):
        """The command the actuation manager applied during the last control period."""
        self.mpc.report_applied(steer, speed)
        if self.delay_predictor is not None:
            self.delay_predictor.report(steer, speed)
        if self.residual is not None:
            self.residual.reported(steer, speed)

    def set_parameters(self, values):
        """Sets the MPC's runtime parameters by name: the car's model, margins and penalties (`progress_mpc.runtime`).

        Also for the model the delay prediction steps (set up `use_model_delay_prediction` first). Returns whether the
        planner took them: False only for an AC4MPC built before it had runtime parameters (its model compiled in).
        Raises ValueError for an unknown name or a value the solver refuses.
        """
        planner = getattr(self.delay_predictor, 'planner', None)
        if planner is not None and planner is not self.mpc:
            planner.set_parameters(values)
        if not hasattr(self.mpc, 'set_parameters'):
            return False
        self.mpc.set_parameters(values)
        if any(not name.startswith(('q_', 'wall_', 'track_')) for name in values):  # the model, not only the cost
            self._corner_limits = None
            self._hand_over_raceline()
        return True

    def use_model_delay_prediction(self):
        """Makes `advance_state` step the MPC's model with the applied commands instead of holding the velocities."""
        try:
            from progress_mpc.delay import DelayPredictor
        except ImportError as e:
            raise RuntimeError("model delay prediction needs a progress_mpc with progress_mpc.delay: "
                               "update the submodule and rebuild") from e
        planner = self.mpc
        if not hasattr(planner, 'model_step'):  # the AC4MPC planner: the same model through the plain MPC's export
            from progress_mpc import ProgressMpc
            planner = ProgressMpc()
        self.delay_predictor = DelayPredictor(planner)

    def advance_state(self, x, y, yaw, vx, vy, yaw_rate, lag):
        """``(x, y, yaw, vx, vy, yaw_rate)`` of the centre-of-gravity state `lag` seconds later."""
        if self.delay_predictor is None:
            x, y, yaw = extrapolate_state(x, y, yaw, vx, vy, yaw_rate, lag)
            return x, y, yaw, vx, vy, yaw_rate
        state = self.delay_predictor.predict((x, y, yaw, vx, vy, yaw_rate), lag, self.mpc.steer_estimate)
        return tuple(float(value) for value in state[:6])

    def main_loop(self, x, y, yaw, vx, vy, yaw_rate):
        """The next (speed, steer) for the centre-of-gravity state in the map frame (body-frame velocities)."""
        now = self.clock()
        window = self._window
        if self._last_call is not None:
            window['period'].append(now - self._last_call)
        self._last_call = now
        if self._expected is not None:
            (ex, ey), when = self._expected
            if 0.5 * self.mpc.control_dt < now - when < 2.0 * self.mpc.control_dt:  # a late cycle compares a different instant
                window['prediction_error'].append(float(np.hypot(x - ex, y - ey)))
        recovering = self.recovery is not None and self.recovery.active
        if recovering:
            steer, speed = 0.0, 0.0  # the planner is not asked while the maneuver drives
            self._interrupt_learning()
        else:
            steer, speed = self._plan(x, y, yaw, vx, vy, yaw_rate, now)
            self._learn(x, y, steer, speed)
        if self.recovery is not None:
            takeover = self.recovery.update(now, x, y, yaw, vx, speed)
            if takeover is not None:
                speed, steer = takeover
                self.last_cmd = (steer, speed)
                self._expected = None  # the plan says nothing about where the maneuver takes the car
                self._interrupt_learning()
            elif recovering:  # handed back: the plan and the command history are from before the maneuver
                self.last_cmd = None
                self.mpc.reset()
                steer, speed = self._plan(x, y, yaw, vx, vy, yaw_rate, now)
                self._learn(x, y, steer, speed)
        window['cycles'] += 1
        return speed, steer

    def _plan(self, x, y, yaw, vx, vy, yaw_rate, now):
        """One planner step, with its statistics; returns (steer, speed)."""
        window = self._window
        steer, speed = self.mpc.step(np.array([x, y, yaw, vx, vy, yaw_rate]))
        speed = lift_speed(speed, self.min_speed)
        self.last_cmd = (steer, speed)

        stats = self.mpc.stats
        solve = float(stats['solve_seconds'])
        if self._solve_seconds is None:
            self._solve_seconds = solve
        else:
            self._solve_seconds += SOLVE_SMOOTHING * (solve - self._solve_seconds)
        window['solve_ms'].append(1e3 * stats['solve_seconds'])
        window['solver_ms'].append(1e3 * stats['solver_only_seconds'])
        window['iterations'].append(stats['iterations'])
        window['slack'].append(stats['slack_max'])
        self.solved_status = stats['status']
        self.failures = stats['failures']
        plan, frenet = np.asarray(self.mpc.plan_world), np.asarray(self.mpc.plan_frenet)
        if len(plan) > 1:
            self._expected = ((plan[1, 0], plan[1, 1]), now)
        if len(frenet):
            self.lateral_error = float(frenet[0, 1])  # the car's offset from the centerline
        return steer, speed

    @staticmethod
    def _empty_window():
        return {'period': [], 'prediction_error': [], 'solve_ms': [], 'solver_ms': [], 'iterations': [], 'slack': [],
                'odom_age': [], 'cycles': 0}

    def diagnostics(self):
        """Numbers over the cycles since the last call, and what is cumulative; ``{key: value}`` (NaN if no data).

        - ``prediction_error_*``: how far the car was from where the plan put it one period earlier (m). The clearest
          sign of model mismatch, or of a command that is not what the car did.
        - ``period_*``: time between cycles (should be ``control_dt``); ``solve_ms_*``: references + solver;
          ``slack_max``: the largest track-limit slack of an accepted plan (m).
        - ``failures``, ``resets``, ``jump_resets``: cumulative.
        - ``recovering``, ``recoveries``, ``recovery_failures``: the multi-point turn, if configured (``recovery.py``).
        """
        w, self._window = self._window, self._empty_window()
        stat = lambda key, fn: float(fn(w[key])) if len(w[key]) else float('nan')
        return {
            'cycles': float(w['cycles']),
            'control_dt_ms': 1e3 * self.mpc.control_dt,
            'period_mean_ms': 1e3 * stat('period', np.mean), 'period_max_ms': 1e3 * stat('period', np.max),
            'solve_ms_mean': stat('solve_ms', np.mean), 'solve_ms_max': stat('solve_ms', np.max),
            'solver_ms_max': stat('solver_ms', np.max),
            'iterations_mean': stat('iterations', np.mean), 'iterations_max': stat('iterations', np.max),
            'slack_max': stat('slack', np.max),
            'prediction_error_mean': stat('prediction_error', np.mean), 'prediction_error_max': stat('prediction_error', np.max),
            'odom_age_max_ms': 1e3 * stat('odom_age', np.max),
            'lateral_error': self.lateral_error, 'steer_estimate': float(self.mpc.steer_estimate),
            'failures': float(self.failures), 'resets': float(self.resets), 'jump_resets': float(self.jump_resets),
            'recovering': float(self.recovery is not None and self.recovery.active),
            'recoveries': float(self.recovery.maneuvers if self.recovery is not None else 0),
            'recovery_failures': float(self.recovery.failures if self.recovery is not None else 0),
            **self._candidate_wins(),
            **(self.learning.diagnostics() if self.learning is not None else {}),
            **(self.residual.learner.diagnostics() if self.residual is not None else {}),
        }

    def _candidate_wins(self):
        """Cumulative steps each AC4MPC branch won (empty for the plain MPC): the actor's rollout and the two solvers."""
        wins = getattr(self.mpc, 'candidate_wins', None)
        if wins is None:
            return {}
        return {f'wins_{name}': float(wins.get(name, 0)) for name in ('mpc_active', 'mpc_parallel', 'actor', 'fallback')}

    def verdict(self, d):
        """``(level, message)`` for a ``diagnostics()`` dict: the first thing wrong, most severe first."""
        budget = d['control_dt_ms']
        if d['cycles'] == 0:
            return 'warn', 'no MPC cycles (waiting for the track or the odometry)'
        if d['recovering']:
            return 'warn', f'turning the car around: {self.recovery.last_event}'
        if d['failures'] > self._failures_reported:
            self._failures_reported = d['failures']
            return 'error', f"solver failed ({self.solved_status}); {int(d['failures'])} failures so far"
        self._failures_reported = d['failures']
        if d['solve_ms_max'] > budget:
            return 'warn', f"solve took {d['solve_ms_max']:.1f} ms, over the {budget:.0f} ms period"
        if d['period_max_ms'] > 2.0 * budget:
            return 'warn', f"cycle period reached {d['period_max_ms']:.0f} ms (nominal {budget:.0f})"
        if d['odom_age_max_ms'] > MAX_ODOM_AGE_MS:
            return 'warn', f"odometry up to {d['odom_age_max_ms']:.0f} ms old"
        if d['slack_max'] > 0.05:
            return 'warn', f"track limit violated by up to {100 * d['slack_max']:.0f} cm in the plan"
        if d['prediction_error_max'] > 0.2:
            return 'warn', f"the car was {100 * d['prediction_error_max']:.0f} cm from the plan's prediction"
        return 'ok', 'solving'

