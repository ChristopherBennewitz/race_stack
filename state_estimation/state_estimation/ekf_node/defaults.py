"""Nominal values of the simulator-model EKF, shared by the node (as ROS parameter defaults) and the offline tools.

Names are the node's ``sim_*`` parameters without the prefix. ROS-free on purpose, so the replay and the tuner
can use exactly what the node runs with.
"""
import math
import os
from pathlib import Path

from .models import VehicleModelParams

# Actuator model, fitted by the simulator's sysid (runs/sysid/fit/20261024-110517): the steering command is
# delayed by steer_delay, then followed through one lag of steer_latency, and the speed command is delayed by
# speed_delay before the speed loop. The rest are the nominal values of
# f1tenth_parallel_sim/configs/f1tenth_car.toml.
MODEL = {
    'steer_gain': 1.43527, 'steer_bias': 4.20711e-05, 'steer_asymmetry': 0.0,
    'steer_delay': 0.0458081, 'steer_latency': 0.0441209,
    'speed_delay': 0.0101888,
    'drive_gain': 9.18827, 'brake_gain': 6.51316,
    'front_drive_frac': 0.5, 'constraint_time_constant': 0.03,
    'blend_center': 0.6, 'slip_speed_regularizer': 0.1,
    'mass': 3.718, 'yaw_inertia': 0.0561,
    'front_axle_distance': 0.17334, 'rear_axle_distance': 0.14766,
    'cg_height': 0.074,
    'front_B': 59.9965, 'front_C': 1.00053, 'front_D': 0.52523, 'front_E': 0.0,
    'rear_B': 49.5247, 'rear_C': 1.00001, 'rear_D': 0.624743, 'rear_E': 0.0,
    'imu_x': 0.07,
}

# Process and measurement noise of the LOCAL filter (the one that gives the localization its odometry prior), fitted by
# misc/ekf_tune.py on the six sysid takes of 2026-10-18 (maximum likelihood of the IMU and VESC innovations, held-out
# takes checked; variant "IMU yaw terms fixed"). `R_vesc[vx]`, `R_imu[yaw]` and `R_imu[yaw_rate]` are held at their earlier
# values: left free, the fit made the filter copy the wheel speed and the IMU heading, which raised the likelihood
# and left the velocity error against the SLAM reference no better. Q[x] and Q[y] are not determined by the data (the
# position has no measurement) and keep their earlier values. The covariances went from 2-4x over-confident
# (NIS 8-17 against 4-6 expected) to calibrated; velocity accuracy is unchanged.
#
# VESC pose is not fused (huge R): its x/y/yaw are dead-reckoned in a frame with an arbitrary yaw origin, which would fight
# the IMU heading. The IMU accelerations are fused so the speed is not carried by the command model alone. The accelerometer
# follows the car through a first-order lag of imu_accel_lag (the sensor's low-pass), so it is fused raw
# (no EMA, which would add lag) against the predicted acceleration passed through that lag. The lag is fitted on the
# long drives of data/sysid_20261011 against d(vesc speed)/dt and v * yaw_rate at the IMU (sysid/latency.py);
# imu_accel_bias is the constant offset those fits leave (mounting tilt).
#
# Refit on 2026-10-25 for the actuator parameters of MODEL above (the sim's re-identified car: steer and speed delays, speed
# loop gains, tire curves), same data and same fixed terms, plus Q[x], Q[y] held: three seeds agree. Held-out likelihood
# 1.782 -> 1.753 per sample, velocity error unchanged within the reference's noise (vx 0.203 -> 0.211, wz 0.167 -> 0.165).
NOISE = {
    'R_imu': [0.1, 0.0009, 1.392, 2.136],  # yaw, yaw rate, ax, ay
    'imu_accel_bias': [0.05, 0.56],
    'imu_accel_lag': 0.05,
    'R_vesc': [1000000.0, 1000000.0, 1000000.0, 0.0225, 100.0, 0.8382],  # x, y, yaw, vx, vy, yaw rate
    # base_link vx, vy of the VIO (only with use_vio): basalt_to_ekf_node's twist covariances, which robot_localization
    # fuses too. Not tuned: compare the 'vio' NIS on /state_estimation/diagnostics with its expected value 2.
    'R_vio': [0.05, 0.01],
    'Q': [4.9e-5, 3.6e-5, 0.004351, 0.08596, 0.01918, 0.4135, 0.1037],  # per second, on [x, y, yaw, vx, vy, yaw rate, steer]
    'predict_substep': 0.005,
}

# The correction's pose stamps lag the car by pose_delay (the scan match, TF lookup and republish). 10 ms is what the pose
# innovations favoured on independent (scan-only) SLAM poses of all six takes, with the car model of MODEL above; the
# likelihood is flat from 0 to 20 ms and clearly worse from 45 ms. With the car parameters before 2026-10-24 the optimum
# was 20 ms, so it moves with the actuator delays in MODEL. See docs, section 5c.
POSE_DELAY = 0.01


# The map-frame pose as local odometry plus a low-passed map->odom (MapOdomCorrection). tau is set from
# misc/ekf_correction_sweep.py; the gate is geometric because there is no filter covariance to normalise with. The C++
# map_odom_node has its own copy of these defaults (state_transforms, map_odom_correction.hpp): change both.
CORRECTION = {
    'tau': 0.15,  # bandwidth of the correction: ~5 cm from the pose
    'smooth': 0.05,  # extra output lag; takes the per-pose step out of the position (jitter 103 -> 32)
    'pose_delay': POSE_DELAY,
    'gate_distance': 2.0,  # m: only a kidnapping; a smaller step (a loop closure) is absorbed at the filter's own pace
    'gate_angle': 1.0,  # rad
    'reseed': 15,  # consecutive rejected poses before the correction is set from the pose
    'std': [0.05, 0.05, 0.03],  # reported pose uncertainty added to the local filter's, [x, y, yaw]
    'std_growth': [0.1, 0.1, 0.05],  # ... and how fast it grows per second without a SLAM pose
}


def vehicle_model_params(get=MODEL.__getitem__):
    """``VehicleModelParams`` from ``get(name)``, which returns the value of one MODEL entry."""
    return VehicleModelParams(
        m=get('mass'), I_z=get('yaw_inertia'), l_f=get('front_axle_distance'), l_r=get('rear_axle_distance'),
        h_cg=get('cg_height'),
        Bf=get('front_B'), Cf=get('front_C'), Df=get('front_D'), Ef=get('front_E'),
        Br=get('rear_B'), Cr=get('rear_C'), Dr=get('rear_D'), Er=get('rear_E'),
        front_drive_frac=get('front_drive_frac'), constraint_time_constant=get('constraint_time_constant'),
        blend_center=get('blend_center'), slip_speed_regularizer=get('slip_speed_regularizer'),
        steer_gain=get('steer_gain'), steer_bias=get('steer_bias'), steer_asymmetry=get('steer_asymmetry'),
        steer_delay=get('steer_delay'), steer_latency=get('steer_latency'), speed_delay=get('speed_delay'),
        drive_gain=get('drive_gain'), brake_gain=get('brake_gain'),
        imu_x=get('imu_x'))


# Rotation of the IMU frame in base_link (R, so that v_base = R @ v_imu), from the car's static_transforms.yaml: NUC2 mounts the IMU
# at +90 degrees about z. The node gets it from the TF tree through imu_transformer; the offline tools (misc/ekf_replay.py)
# rotate the raw angular velocity and acceleration by it. A car with a tilt in its quaternion (NUC7: 1.6 degrees, so that
# gravity reads on z only) needs all three rows: with the yaw alone the resting accelerometer reads 0.3 m/s^2 in ax and ay.
IMU_ROTATION = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


def _rotation_from_quaternion(qx, qy, qz, qw):
    return [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]


def _rotation_from_rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


# The vehicle model's entries of MODEL in a car's file (progress_mpc's cars/<car>.toml, shared with the MPC and the
# simulator): MODEL name -> (section, key). The rest of MODEL (imu_x) and NOISE are the EKF's own, in its ekf.yaml.
CAR_FILE_KEYS = {
    'mass': ('vehicle', 'm'), 'yaw_inertia': ('vehicle', 'I_z'),
    'front_axle_distance': ('vehicle', 'l_f'), 'rear_axle_distance': ('vehicle', 'l_r'),
    'cg_height': ('vehicle', 'h_cg'),
    **{name: ('vehicle', name) for name in (
        'steer_gain', 'steer_bias', 'steer_asymmetry', 'steer_delay', 'steer_latency', 'speed_delay', 'drive_gain',
        'brake_gain', 'front_drive_frac', 'constraint_time_constant', 'blend_center', 'slip_speed_regularizer')},
    **{f'{axle}_{key}': (f'pacejka.{axle}', key) for axle in ('front', 'rear') for key in 'BCDE'},
}


def _load_toml(path):
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 (Humble)
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            import toml
            return toml.loads(Path(path).read_text())
    return tomllib.loads(Path(path).read_text())


def model_from_car_file(path):
    """The MODEL entries a car's file sets (``CAR_FILE_KEYS``), by MODEL name."""
    data = _load_toml(path)
    out = {}
    for name, (section, key) in CAR_FILE_KEYS.items():
        table = data
        for part in section.split('.'):
            table = table.get(part, {})
        if key in table:
            out[name] = float(table[key])
    return out


def car_file(car):
    """progress_mpc's ``cars/<car>.toml``: in the race_stack sources next to this package, else the installed share.

    None if there is none.
    """
    name = f'{car.lower()}.toml'
    local = Path(__file__).resolve().parents[3] / 'progress_mpc' / 'cars' / name
    if local.exists():
        return local
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
        path = Path(get_package_share_directory('progress_mpc')) / 'cars' / name
    except (ImportError, PackageNotFoundError):
        return None
    return path if path.exists() else None


def apply_car_config(config_dir):
    """Overrides MODEL and NOISE with a car's ``ekf.yaml`` and its file (``car_file``), IMU_ROTATION with its
    ``static_transforms.yaml``.

    ``config_dir`` is a ``stack_master/config/<CAR>`` directory. For the offline tools, which have no ROS parameter
    server; set ``EKF_CAR_CONFIG_DIR`` to apply it when this module is imported (worker processes inherit it). The car
    file wins over ``ekf.yaml``, as in the launch.
    """
    import yaml

    global IMU_ROTATION
    config_dir = Path(config_dir)
    if (config_dir / 'ekf.yaml').exists():
        params = yaml.safe_load((config_dir / 'ekf.yaml').read_text())['/**']['ros__parameters']
        for key, value in params.items():
            name = key[len('sim_'):] if key.startswith('sim_') else key
            target = MODEL if name in MODEL else NOISE if name in NOISE else None
            if target is None:
                raise KeyError(f'{config_dir / "ekf.yaml"}: {key} is not a MODEL or NOISE entry')
            target[name] = value
    path = car_file(config_dir.name)
    if path is not None:
        MODEL.update(model_from_car_file(path))
    if (config_dir / 'static_transforms.yaml').exists():
        for transform in yaml.safe_load((config_dir / 'static_transforms.yaml').read_text())['transforms']:
            if transform['child'] == 'imu':
                if 'quat' in transform:
                    IMU_ROTATION = _rotation_from_quaternion(*transform['quat'])
                else:
                    IMU_ROTATION = _rotation_from_rpy(*transform['rpy'])


if os.environ.get('EKF_CAR_CONFIG_DIR'):
    apply_car_config(os.environ['EKF_CAR_CONFIG_DIR'])
