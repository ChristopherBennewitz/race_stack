# Controller Manager
![Controller Architecture](./misc/controller_arch.png)

This controller package implements the following controllers:
- [MAP controller](#model--and-acceleration-based-pursuit-map-controller)
- [Pure Pursuit controller](#pure-pursuit-pp-controller)
- [MPC controllers (STMPC, KMPC)](#mpc-controllers-stmpc-kmpc)
- [Follow the Gap controller](#follow-the-gap-ftg-controller)

The `controller_manager` implemented in `controller_manager.py` initializes the needed controllers. It runs at a specified loop rate where in each cycle the next control inputs are calculated via the choosen controller.

## Input/Output Topic Signature
This nodes subscribes to:
- `/perception/obstacles`: Subscribes to the obstacle array.
- `/state_estimation/odom`: Reads the car's velocity.
- `/car_state/frenet/odom`: Reads the car's state in the Frenet frame.
- `/global_waypoints`: Subscribes to global waypoints.
- `/local_waypoints`: Subscribes to local waypoints.
- `/state`: Current state from the state machine.
- `/vesc/sensors/imu/raw`: Reads the IMU measurements.
- `/scan`: Reads the LiDAR scans.
- `/l1_param_cb`: Listens to the L1 parameters.


The node publishes to:
- `/drive`: Publishes the control commands.
- `/lookahead_point`: Publishes lookahead point marker.
- `/steering`: Publishes steering arrow marker.
- `/trailing_opponent_marker`: Published trailing opponend marker.
- `/my_waypoints`: Publishes marker array of the received waypoints.
- `/l1_distance`: Publishes the L1 distance.
- `/trailing/gap_data`: Publishes the PID data for trailing.

# Model- and Acceleration-based Pursuit (MAP) controller
The MAP Controller based on [Model- and Acceleration-based Pursuit Controller for High-Performance Autonomous Racing](https://arxiv.org/pdf/2209.04346.pdf) calculates and publishes the optimal steering angle based on a vehicle model and velocity to track a given trajectory. It is managed by the `controller_manager.py` node.

## Longitudinal controller
The speed from the global optimizer is propagated to compensate for the delay and scaled according to the lateral error and the curvature of the waypoints. 


`<parameter_name>`: description [minimum, maximum, tuned]

- `speed_lookahead`: Lookahead time in seconds to account for actuation and computation delay [0, ∞, 0.25]
- `lat_err_coeff`: How much of the lateral error is taken into account to smoothly rejoin the trajectory. Higher values increase the dependence of the lateral error on the speed reduction. [0, 1, 1]


### Trailing Controller

- `trailing_gap`: reference gap to the to-be-trailed opponent in meters[0, ∞, 1.5] 
- `trailing_p_gain`: P-Gain of trailing controller [0, ∞, 1]
- `trailing_i_gain`: I-Gain of trailing controller [0, ∞, 0]
- `trailing_d_gain`: D-Gain of trailing controller [0, ∞, 0.2]
- `blind_trailing_speed`: Minimal Trailing speed when opponent not in line-of-sight [0, ∞, 1.5]
- `prioritize_dyn`: Ignore static obstacles, when a dynamic obstacle is present [False, True, True]


## Lateral controller
It uses the L1 guidance described in this paper: [Model- and Acceleration-based Pursuit Controller for High-Performance Autonomous Racing](https://arxiv.org/abs/2209.04346). 

The idea is to compute the lateral acceleration and covert this with a lookup table into steering angles.
To prevent oscillations when driving fast and to be able to track small curvatures, the L1 is scaled with delay compensated speed. For the lookup, the speed is propagated to compensate for the steering delay.
When accelerating faster then 1 m/s^2, the steering is reduced and for deacceleration higher than -1m/s^2 the steering is increased.


- `m_l1`: Proportional term for the affine mapping of the velocity to the lookahead distance
for the MAP controller [0, ∞, 0.6] 
- `q_l1`: Offset term for the affine mapping of the velocity to the lookahead distance. [−∞, ∞, -0.18]
- `t_clip_min`: clipping value for minimal L1 distance [0, ∞, 0.8]
- `t_clip_max`: clipping value for maximal L1 distance [0, ∞, 5]

![visualisation of L1 distance calculation](misc/l1_dist.png)

At high speeds the steering is downscaled by a factor to reduce tire slipping 
- `start_scale_speed`: start of downscaling speed range [0, ∞, 7]
- `end_scale_speed`: end of downscaling speed range [0, ∞, 8]
- `downscale_factor`: percent of steer downscaling [0, 100, 20]

- `steer_boost_per_mps`: steering multiplier added per m/s [0, 0.5, 0.1]

- `steer_boost_max`: maximum speed-dependent steering multiplier [1, 2, 1.25]

![visualisation of speed scaling](misc/speed_scaling.png)
- `acc_scaler_for_steer`: when accelerating stronger than 1m/s^2 the steering is increased by this factor [1, ∞, 1.2]
- `dec_scaler_for_steer`: when accelerating stronger than -1m/s^2 the steering is reduced by this factor [0, 1, 0.9]
- `speed_lookahead_for_steer`: Lookahead time in seconds propagate velocity, for steering lookup. Can increase laptime by cutting more corners [0, 0.2, 0]


## Basic Use

The controller can be started by using the following command:
```
ros2 launch controller controller_launch.xml mode:=MAP
```

However we suggest to use the launch files present in the `stack_master package`.

### RL mode (optional)
`mode:=RL` runs a PPO/RMA policy trained in `f1tenth_parallel_sim`. It needs PyTorch, which the docker image installs (CPU build, `.install_utils/torch_setup.sh`); the classical modes work without it.
```
ros2 launch controller controller_launch.xml mode:=RL checkpoint:=/path/to/ckpt.pt device:=cpu direction:=ccw
```
It uses `/centerline_waypoints` and `/state_estimation/odom`, and runs at the policy's training control rate.

A policy trained with obstacles or opponents (`f1tenth_parallel_sim`'s `env.obstacles` / `env.opponents`) also gets the tracker's
`/perception/obstacles`, so the perception must run. The checkpoint's config says so, and how many obstacles, how far and in which field of view
it sees them; there is nothing to set. `ObstacleObserver` (`controller/rl/observation.py`) moves them from the raceline of `/global_waypoints`
into the car's frame, with the speeds along the centerline in the driving direction, as the sim does (compared in its
`tests/test_car_obstacles.py`).

- Without the raceline or the tracker, or with detections older than `max_obstacle_age_s` (0.3), the controller publishes no command, as with
  stale odometry. An empty message means a free track. A silent lidar is not noticed: the
  detector stamps its messages with its own clock and keeps using the last scan.
- The tracker reports an obstacle it has not yet classified as static (`vs` = `vd` = 0), so a car just come into view can look parked for a
  moment; the sim does not model that, and its latency and noise have not been compared with a recording. MPC and AC4MPC do not use the obstacles.

# Pure Pursuit (PP) controller
The goal of the Control module within the ForzaETH Race Stack is to enable performant, safe, and consistent lap completions by accurately tracking a trajectory provided by the local planner.
The velocity and steering commands are managed, respectively, by the longitudinal and lateral controllers.

## Longitudinal controller
The longitudinal controller computes the desired velocity of the racecar. This velocity is either obtained directly from the velocity of the local trajectory or computed by the trailing controller if the car is trailing an opponent and therefore in the Trailing state.

The speed from the local trajectory is propagated to compensate for the delay and scaled according to the lateral error and the curvature of the waypoints.


### Parameters
- `<parameter_name>`: description [minimum, maximum, tuned]

- `speed_lookahead`: Lookahead time in seconds to account for actuation and computation delay [0, ∞, 0.25]

- `lat_err_coeff`: How much of the lateral error is taken into account to smoothly rejoin the trajectory. Higher values increase the dependence of the lateral error on the speed reduction. [0, 1, 1]


### Trailing Controller Parameters


- `trailing_gap`: reference gap to the to-be-trailed opponent in meters[0, ∞, 1.5] 

- `trailing_p_gain`: P-Gain of trailing controller [0, ∞, 1]

- `trailing_i_gain`: I-Gain of trailing controller [0, ∞, 0]

- `trailing_d_gain`: D-Gain of trailing controller [0, ∞, 0.2]

- `blind_trailing_speed`: Minimal Trailing speed when opponent not in line-of-sight [0, ∞, 1.5]

- `prioritize_dyn`: Ignore static obstacles, when a dynamic obstacle is present [False, True, True]


## Lateral controller
The Pure Pursuit controller computes the steering angle via geometric considerations.
To prevent oscillations when driving fast and to be able to track small curvatures, the L1 is scaled with delay compensated speed. For the steering angle caculations, the speed is propagated to compensate for the steering delay.
When accelerating faster then 1 m/s^2, the steering is reduced and for deacceleration higher than -1m/s^2 the steering is increased.

### Parameters

- `m_l1`: Proportional term for the affine mapping of the velocity to the lookahead distance
for the PP controller [0, ∞, 0.6] 

- `q_l1`: Offset term for the affine mapping of the velocity to the lookahead distance. [−∞, ∞, -0.18]

- `t_clip_min`: clipping value for minimal L1 distance [0, ∞, 0.8]

- `t_clip_max`: clipping value for maximal L1 distance [0, ∞, 5]

![visualisation of L1 distance calculation](misc/l1_dist.png)

At high speeds the steering is downscaled by a factor to reduce tire slipping 

- `start_scale_speed`: start of downscaling speed range [0, ∞, 7]

- `end_scale_speed`: end of downscaling speed range [0, ∞, 8]

- `downscale_factor`: percent of steer downscaling [0, 100, 20]

- `steer_boost_per_mps`: steering multiplier added per m/s [0, 0.5, 0.1]

- `steer_boost_max`: maximum speed-dependent steering multiplier [1, 2, 1.25]

![visualisation of speed scaling](misc/speed_scaling.png)

- `acc_scaler_for_steer`: when accelerating stronger than 1m/s^2 the steering is increased by this factor [1, ∞, 1.2]

- `dec_scaler_for_steer`: when accelerating stronger than -1m/s^2 the steering is reduced by this factor [0, 1, 0.9]

- `speed_lookahead_for_steer`: Lookahead time in seconds propagate velocity, for steering lookup. Can increase laptime by cutting more corners [0, 0.2, 0]


## Basic Use

The controller can be started by using the following command:
```
ros2 launch controller controller_launch.xml mode:=PP
```

However we suggest to use the launch files present in the `stack_master package`.


# MPC controllers (STMPC, KMPC)

The algorithms live in the [`forzaeth_mpc`](../forzaeth_mpc) submodule. `controller_manager.py` only wraps them. They need acados, so they are imported only when `mode` is `STMPC` or `KMPC`.

- `STMPC`: single-track MPC with the Pacejka tires of `config/<racecar_version>/pacejka/<floor>/default.yaml`. If the solver fails, the MAP controller takes over for that cycle.
- `KMPC`: kinematic bicycle MPC. No tire model.

## Parameters
Both read `car_model.yaml` and the trailing parameters of `l1_params.yaml` from `stack_master/config/<racecar_version>/`, plus:
- `single_track_mpc_params.yaml` (STMPC) or `kinematic_mpc_params.yaml` (KMPC): weights, constraints and horizon.
- `delta_min` / `delta_max` must equal `steering_min` / `steering_max` in the car's `vesc.yaml`. Otherwise the MPC plans steering angles that the actuation manager clips. `stack_master/test/test_configs.py` checks this.
- `config/DEFAULT/single_track_mpc_dyn_params.yaml` / `kinematic_mpc_dyn_params.yaml`: the parameters that can be tuned online (e.g. with `rqt_reconfigure`) and their ranges. The starting values come from the car's config.

On first start acados generates and compiles the solver in `~/.ros/forzaeth_mpc/<mode>/`. This takes a while.

## Topics
- `/mpc_controller/states`: predicted states over the horizon.
- `/mpc_controller/horizon_cost`: solver cost (STMPC only).

## Basic Use
```
ros2 launch stack_master time_trials_launch.xml ctrl_algo:=STMPC
```


# Follow The Gap (FTG) controller

## Description
The Follow-The-Gap (FTG) Controller is a simple reactive controller which uses directly the LiDAR scans and the car's pose to compute and publish the velocity and steering angle of the car. In our race stack, the FTG controller is mainly used for mapping, so that we do not have to drive manually around the track. However, even though never used in practice anymore, there is the possibility to set a sector in the state machine as `FTGONLY` and then the FTG controller managed by `controller_manager.py` is used during these sectors.

 ## Parameters
 - `track_width`: Approximate width of the track.
 - `max_speed`: Maximum speed allowed.
 - `safety_radius`: Safety radius to reduce cutting corners.
 - `max_lidar_dist`: Maximum possible scan distance of the LiDAR.
 - `range_offset`: Range of LiDAR points to be considered, only consider `[range_offset,-range_offset]`.
 - `debug`: If set to `True`, the best gap, best point and preprocessed LiDAR scans are published as Markers.


# MPC controller

## Description
`controller/mpc/mpc_controller.py` runs the C++ progress MPC (`progress_mpc`) in the controller manager's `MPC` mode. It plans from the
EKF state in the map frame and returns a speed and a steering angle for the actuation manager.

## Parameters (ROS, set at launch)
- `mpc_latency_comp` (default `True`): the state is moved forward by the time between its sample and the command acting on the car,
  at constant velocity: `mpc_state_lag_s` (estimator lag, 0.012) + the odometry message age (measured from its stamp, at most
  `max_odom_age_s`) + the compute lag.
- `mpc_compute_lag_adaptive` (default `True`): the compute lag is the smoothed measured solve time + `mpc_apply_lag_s` (0.0012), at most one
  control period; with 6.3 ms solves it equals the fixed `mpc_compute_lag_s` (0.0075), which is used until a solve has been timed.
- The car file: the MPC reads the car's model and its margins at start-up from `progress_mpc/cars/<car>.toml` (the car the
  solver was exported for; launch arg `mpc_car_file` for another file). That file is also the EKF's vehicle model and the
  simulator's, so a refit or a new margin is one edit there and a restart, with no export or build. Only a delay that
  crosses a whole 50 ms control period needs a new export (the controller refuses to start and says so).
- `mpc_track_margin`, `mpc_wall_margin`, `mpc_wall_penalty_weight`, `mpc_q_slip`, `mpc_grip_scale` and the cost weights
  `mpc_q_progress`, `mpc_q_steer_rate`, `mpc_q_vel_rate`, `mpc_q_steer_accel`, `mpc_q_vel_accel`, `mpc_q_line`, `mpc_q_speed` (launch args of the same
  name, default -1: the car file's `[mpc]` value, else the export's): override the margins, penalties and weights at start-up.
  Once the MPC is up the parameters hold the values in use, with a range, so `rqt_reconfigure` shows each as a slider
  (100 positions over its range; the text box takes any value in it), and a change applies from the next control step,
  e.g. `ros2 param set /controller mpc_wall_margin 0.18`. A value outside the range is refused. Changes last until the
  controller restarts; to keep one, put it in the car file's `[mpc]` section. `time_trials_launch.xml` does not pass these
  launch args on. AC4MPC (`mode:=AC4MPC`) takes the same parameters, from the same car file, launch args and sliders; its
  critic's weight in the cost follows `q_progress`. (An AC4MPC built before these existed has them compiled in: it warns
  and declares none.)
- `mpc_raceline` (default `False`, `MPC` mode only, also an argument of `time_trials_launch.xml`): follow the optimized raceline, as
  STMPC does, instead of maximizing progress. It sets `q_line` 40, `q_speed` 10 (STMPC's `qn`, `qv`) and `q_progress` 0
  (`progress_mpc.runtime.RACELINE`); `mpc_q_*` above still override them. The walls still come from the centerline. The speeds are
  those the MPC's own model holds along the line with the car file's tires and steering (`progress_mpc.speed_profile`), since the
  planner's profile is for 12 m/s^2 on every car (NUC6's model: about 5). `mpc_raceline_speed` (default 1.0, also while driving)
  scales them. The speeds of `/global_waypoints_scaled` stay an upper bound, so the sector tuner can slow a sector down but not
  speed it up. The car does not drive without a usable raceline (one off the track is refused with a warning). Unlike STMPC
  it knows no trailing or overtaking.
- `mpc_min_speed_mps` (launch arg `mpc_min_speed`, default 0.3): speed commands between 0.05 m/s and this are raised to it. The
  motor does not turn below about 0.24 m/s (NUC6) while the estimate reports roughly the commanded speed, so the MPC believed the
  car was creeping and held it standing for seconds before the tight corner of dubi_10_12. 0 turns it off.
- `mpc_recovery` (default `False`): when the car stands still and the MPC asks for no speed for a second (it stopped inside the track margin,
  pointing against the track), take over and turn it around with reverse and forward arcs (`controller/mpc/recovery.py`), then hand back
  to the MPC. The arcs are checked against the track's walls, nothing else: a car on a track with other objects must not use it unwatched.
  Needs `mpc_recovery_wheelbase_m` and `mpc_recovery_steer_gain` (road-wheel angle per unit of command) of the car the MPC was exported for, with
  no defaults so that a wrong steering model is never assumed (NUC7: 0.258 and 1.158; NUC6: 0.258, 0.673 and asymmetry 0.151); optional: `mpc_recovery_radius_m` (the circle that
  stands for the car, default the MPC's clearance less its 0.1 m margin), `mpc_recovery_speed_mps` (0.4), `mpc_recovery_clearance_m` (0.06),
  `mpc_recovery_steer_asymmetry` (0.0; uneven steering, left gain = steer_gain * (1 + a), the car TOML's `steer_asymmetry`).
  Lost odometry cancels it. `/controller/diagnostics` reports `recovering`, `recoveries` and `recovery_failures`.

## Recording a bag (MPC, AC4MPC, RL)

`record_bag:=True` starts `ros2 bag record` next to the controller, to evaluate the model's accuracy and the latency handling, or to
collect data for fitting the model:

```bash
ros2 launch controller controller_launch.xml mode:=MPC record_bag:=True            # or via stack_master's time_trials_launch.xml
```

- Written to `bag_dir` (default `race_stack/sysid_bags`, where the sysid controller writes too: `$RACE_STACK_ROOT`, else the parent of
  `$MAPS_DIR`, which the container sets, else `$HOME`) as `bag_name` (default `<mode>_<timestamp>`), by `controller/record_bag.py`.
- The bag is split into one-minute files (`<name>_0.db3`, `_1`, ...) written with SQLite's `resilient` preset, so a power loss or a
  killed recorder costs at most the last messages instead of corrupting the bag. Readers (`ros2 bag`, `rosbags`' `AnyReader`) open
  the folder as one bag. A killed recorder leaves no `metadata.yaml` and the open file's last messages in its `-wal` journal; make
  such a bag readable with `ros2 run controller record_bag --recover <bag folder>` (applies the journals, then `ros2 bag reindex`).
- `run_info.txt` in the bag folder: the commits of race_stack and progress_mpc (`-dirty` with local changes) and the launch args.
- `bag_topics` is the list sysid and the latency tools read (`state_estimation/docs/measured_latencies.md`): `/tf`, `/tf_static`, the
  VESC `/sensors/core`, IMU, `/odom`, the state estimates (`/state_estimation/odom`, `odom_map`, `odom_map_jumps`, diagnostics),
  `/drive`, `/ackermann_cmd_applied`, `/commands/servo/position`, `/commands/motor/speed`, `/controller/diagnostics` (solve time and the
  plan's one-step prediction error), `/controller/mpc/markers`, and the centerline / global waypoints; plus `/rosout` (the controller's
  log: the MPC's values at start-up and every live change) and `/parameter_events` (every parameter change, timestamped, e.g. from
  rqt). `/scan` is left out (large): add it to `bag_topics` if needed.
- Stand still for about 1 s at the start; the speed offset is calibrated from it.

## Learning the model's error on the car

`mpc_residual_learning` (MPC and AC4MPC) learns the error of the MPC model's forward and yaw acceleration while driving
(`progress_mpc/python/progress_mpc/residual.py`; results in the progress_mpc README):

- `off` (default); `shadow`: learns and reports, the MPC keeps the car file's model; `drive`: the MPC and `mpc_delay_prediction:=model`
  use the learned model after 40 updates (2 s of driving above 0.5 m/s).
- It learns from `/odom` (wheel speed) and `/imu` (calibrated gyro), not the EKF. Resets, estimate jumps and the recovery maneuver
  cut the stream but keep the weights; a restart begins from 0.
- `/controller/diagnostics` adds the weights (`residual_vx_*`, `residual_r_*`), `residual_{vx,r}_updates`, `_resets` and `_error_ratio`:
  the learned model's squared one-period error over the plain model's; below 1 it helps.

Start with `shadow` and go to `drive` once `residual_vx_error_ratio` stays clearly below 1. It has not been run on the car yet.

# AC4MPC controller

The controller manager's `AC4MPC` mode (`mode:=AC4MPC`) is the `MPC` mode with the actor- and critic-guided planner of `progress_mpc`
(`progress_mpc.Ac4Mpc`, see its README) in place of the plain one: the same state handling, latency compensation, recovery, diagnostics and
markers, a different solver. It needs `progress_mpc` built with libtorch and `generated_ac4mpc/`.

- `ac4mpc_policy` (required except in `vanilla`): the TorchScript policy, written from a PPO checkpoint by the sim repo's `scripts/export_policy.py` (`python -m ppo.export_policy`). The
  checkpoint must have been trained for the car and the 40 Hz control rate the MPC was exported for.
- `ac4mpc_mode` (`full`): `critic`, `actor`, `full`, or `vanilla` (the same OCP without any RL: no policy is loaded or
  needed, and critic learning is not available). `ac4mpc_value_weight` (0.2): the critic's weight in the QP (the paper's beta).
  `ac4mpc_reinit_period` (5): steps between re-seeding the parallel solver with the actor's rollout. `ac4mpc_eval_correction` (0.0) and
  `ac4mpc_eval_rollout` (0): actor feedback and actor steps past the horizon when a candidate plan is scored.
  `ac4mpc_reseed_from_previous` (False): re-seed the parallel solver from the previous step's actor plan, shifted by one step, instead of a fresh
  rollout. Every `reinit_period`-th step otherwise runs the rollout and then the solve in series, a periodic solve-time peak; this removes it
  (laptop: step p99 6.6 -> 4.2 ms, max 8.6 -> 5.4 ms, same path length and winners).
- `/controller/diagnostics` adds `wins_mpc_active`, `wins_mpc_parallel`, `wins_actor` and `wins_fallback`: how many steps each branch's plan was applied;
  the RViz text shows the branch that won the last step.

```bash
ros2 launch controller controller_launch.xml mode:=AC4MPC ac4mpc_policy:=/path/policy.ts odom_topic:=/state_estimation/odom_map
```

## Learning the critic on the car

The PPO critic is the value of the actor driving alone, not of AC4MPC (actor, two solvers and the critic together). With
`ac4mpc_learning` the car collects what AC4MPC itself drives and fine-tunes the critic on it by temporal-difference learning
(`controller/mpc/critic_learning.py`, built on `progress_mpc/python/progress_mpc/critic_td.py`; the sim runs the same learner
with `scripts/run_mpc.py --finetune-critic`). The actor, the encoders and the OCP never change; only the critic's layers do.

- `ac4mpc_learning` (`off`): `record` writes the stream of observations and rewards to `ac4mpc_learning_dir` (`~/ac4mpc_learning/stream`) and
  changes nothing about the driving. Fine-tune from it offline (below) and load the result as `ac4mpc_policy`. `online` trains on a
  background thread and loads the new critic into the planner between two control cycles (a snapshot every 2 s); the critic's
  weights then change while the car drives. `both` records and learns, and `critic_td.ts` (the critic so far) is written every minute and at shutdown.
- The reward is the one PPO trained with (progress along the centerline, wall proximity, crash, command smoothness), with the weights stored in the exported
  policy; an export from before that (no `reward` buffer) is refused, export it again. The car cannot crash, so a crash is the CoG's collision circle
  touching the wall of the track model (the half-widths of `/centerline_waypoints`), which ends the return with the crash penalty; the stream
  restarts once the car is clear. Cycles the recovery maneuver drives, resets and estimate jumps cut the stream.
- Guards for online learning: `ac4mpc_td_max_drift` (0.1) keeps every critic tensor within that relative distance of the exported one;
  `ac4mpc_td_rollback_factor` (3.0) puts the exported critic back and stops learning if its TD error grows past that multiple of the exported critic's on the same transitions, so faster laps alone do not trip it (an error is
  logged); `ac4mpc_td_lr` (3e-6) and `ac4mpc_td_max_updates_per_second` (20) bound the step and the CPU load (the trainer runs on one torch thread); `ac4mpc_td_n_step` (10, 0.5 s at 20 Hz) is the return length and
  `ac4mpc_td_jacobian_coef` (0) the weight of the input-Jacobian penalty of the PPO option, which keeps the gradient the QP linearizes smooth.
- `/controller/diagnostics` adds `td_pushes`, `td_terminations` and, when learning, `td_transitions`, `td_updates`, `td_error`, `td_drift`, `td_rolled_back`, and `td_error_ema` / `td_error_exported_ema`: the learned and the exported critic's TD error on the same minibatches, smoothed. `td_error_ratio` is learned / exported: below 1 the learning helps (on the data it trains on).

```bash
ros2 launch controller controller_launch.xml mode:=AC4MPC ac4mpc_policy:=/path/policy.ts ac4mpc_learning:=record
python progress_mpc/scripts/finetune_critic.py --policy policy.ts --recording ~/ac4mpc_learning/stream --out policy_td.ts
```

The script replays the recording through the same learner, holds out the last tenth of it and prints the held-out TD error before and after; deploy
the result only when that went down. Run the first drives with `record` and a safety driver: nothing here has been run on the car yet, and the reward's
wall distance uses the track's half-widths, not a map.
