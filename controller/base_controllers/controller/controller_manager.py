import math
import os
import time

import yaml
import rclpy
from stack_master.qos import LATCHED_QOS
import numpy as np
from scipy.spatial.transform import Rotation
from rclpy.duration import Duration
from rclpy.node import Node
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.parameter import Parameter
from rclpy.client import Client
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rcl_interfaces.srv import GetParameters

from ament_index_python import get_package_share_directory
from ackermann_msgs.msg import AckermannDriveStamped
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from f110_msgs.msg import (CarStateStamped, GapData, ObstacleArray, PidData, Wpnt, WpntArray)
from geometry_msgs.msg import Point, PointStamped, Pose, PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Float32, Float32MultiArray, Float64, String, UInt32
from visualization_msgs.msg import Marker, MarkerArray
from frenet_conversion.frenet_converter import FrenetConverter

from controller.map import MAP_Controller
from controller.pp import PP_Controller
from controller.ftg import FTG_Controller
from controller.frames import pose_in_frame
from controller.mpc.mpc_controller import base_link_to_cog
from rcl_interfaces.msg import ParameterValue, ParameterType, ParameterDescriptor, FloatingPointRange, IntegerRange, SetParametersResult
from tf_transformations import quaternion_from_euler
from tf2_ros import Buffer, TransformListener

from forza_config_ros import get_remote_parameter

from typing import List, Dict, Union


class Controller(Node):
    # Modes driven by the centerline and the state estimate alone: no global waypoints, Frenet converter or L1 tuning.
    STANDALONE_MODES = ("RL", "MPC", "AC4MPC")
    # rqt_reconfigure slider ranges (from, to) of the progress MPC's runtime settings (`progress_mpc.runtime.OCP`),
    # declared as ``mpc_<name>``. A slider has 100 positions over its range; its text box takes any value in it. No
    # step: a car file's value need not sit on a grid, and a range widens to a start-up value outside it.
    MPC_SLIDERS = {
        'track_margin': (0.0, 0.3),
        'wall_margin': (0.01, 0.5),
        'wall_penalty_weight': (0.0, 40.0),
        'q_slip': (0.0, 25.0),
        'grip_scale': (0.5, 1.2),
        'q_progress': (0.0, 3.0),
        'q_steer_rate': (0.0, 150.0),
        'q_vel_rate': (0.0, 0.2),
        'q_steer_accel': (0.0, 1500.0),
        'q_vel_accel': (0.0, 250.0),
        'q_line': (0.0, 200.0),
        'q_speed': (0.0, 50.0),
    }

    def __init__(self):
        super().__init__('controller_manager',
                         allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)

        # remote parameters
        self.map_path = get_remote_parameter(self, '/global_parameters', 'map_path')
        self.racecar_version = get_remote_parameter(self, '/global_parameters', 'racecar_version')
        self.floor = get_remote_parameter(self, '/global_parameters', 'floor')
        self.sim = get_remote_parameter(self, '/global_parameters', 'sim')
        # The RL policy and the MPC run without the state machine, which is the only other user of this rate.
        self.state_machine_rate = (None if self.get_parameter('mode').value in self.STANDALONE_MODES
                                   else get_remote_parameter(self, 'state_machine', 'rate_hz'))

        # variables
        self.rate = 40
        self.state = "GB_TRACK"

        self.mode = self.get_parameter('mode').value
        self.mapping = self.get_parameter('mapping').value

        # Publishers
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.publish_topic = '/drive'  # TODO adapt car topic name here
        self.drive_pub = self.create_publisher(AckermannDriveStamped, self.publish_topic, 10)
        self.steering_pub = self.create_publisher(Marker, 'steering', 10)
        self.lookahead_pub = self.create_publisher(Marker, 'lookahead_point', 10)
        self.trailing_pub = self.create_publisher(Marker, 'trailing_opponent_marker', 10)
        self.waypoint_pub = self.create_publisher(MarkerArray, 'my_waypoints', 10)
        self.l1_pub = self.create_publisher(Point, 'l1_distance', 10)
        self.gap_data = self.create_publisher(PidData, '/trailing/gap_data', 10)

        self.track_length = None
        self.opponent = None
        self.waypoint_array_in_map = None
        self.speed_now = None
        self.position_in_odom = None
        self.map_to_odom_yaw = None  # yaw of the odom frame in map, to compare the car's yaw with the global raceline
        self.position_in_map_frenet = None
        self.waypoint_safety_counter = 0

        # buffers for improved computation
        self.waypoint_array_buf = MarkerArray()
        self.markers_buf = [Marker() for _ in range(1000)]

        # controller choice
        # TODO having to set prioritize_dyn like this is really ugly.
        if self.mode == "MAP":
            self.get_logger().info("Initializing MAP  controller")
            self.init_map_controller()
            self.prioritize_dyn = self.l1_params["prioritize_dyn"]
        elif self.mode == "PP":
            self.get_logger().info("Initializing PP controller")
            self.init_pp_controller()
            self.prioritize_dyn = self.l1_params["prioritize_dyn"]
        elif self.mode in ("STMPC", "KMPC"):
            self.get_logger().info(f"Initializing {self.mode} controller")
            # MAP is the STMPC fallback when the solver fails; it also brings the L1/trailing params
            self.init_map_controller()
            self.prioritize_dyn = self.l1_params["prioritize_dyn"]
        elif self.mode == "FTG":
            self.get_logger().info("Initializing FTG controller")
            self.init_ftg_controller()
            self.prioritize_dyn = False
        elif self.mode == "RL":
            self.get_logger().info("Initializing RL controller")
            self.init_rl_controller()
            self.prioritize_dyn = False
        elif self.mode in ("MPC", "AC4MPC"):
            self.get_logger().info(f"Initializing {self.mode} controller")
            self.init_progress_controller(ac4mpc=self.mode == "AC4MPC")
            self.prioritize_dyn = False
        else:
            self.get_logger().error(f"Invalid mode: {self.mode}")
            return

        # Subscribers
        # self.create_subscription(Config,
        # '/l1_param_tuner/parameter_updates',self.l1_params_cb) #l1 param
        # tuning/updating
        self.create_subscription(String, '/state', self.state_cb, 10)
        self.create_subscription(WpntArray, '/global_waypoints', self.track_length_cb, LATCHED_QOS)
        self.create_subscription(ObstacleArray, '/perception/obstacles', self.obstacle_cb, 10)
        self.create_subscription(WpntArray, '/local_waypoints', self.local_waypoint_cb,
                                 10)  # waypoints (x, y, v, norm trackbound, s, kappa)
        # RL and MPC take their state from one odometry topic, in any frame: the local filter's `odom` (needs
        # map->odom) or the smooth `map` estimate (`/state_estimation/odom_map`). The other modes read the local filter's speed.
        odom_topic = '/state_estimation/odom'
        if self.mode in self.STANDALONE_MODES:
            odom_topic = self.get_parameter_or('odom_topic', Parameter('odom_topic', value=odom_topic)).value
        self.odom_topic = odom_topic
        # RL and MPC act on the newest state only: a deeper queue serves old messages first whenever the executor falls
        # behind (a 10-deep queue at 100 Hz is up to 100 ms of lag), so keep just the latest.
        odom_depth = 1 if self.mode in self.STANDALONE_MODES else 10
        self.create_subscription(Odometry, odom_topic, self.odom_cb, odom_depth)  # car speed
        self.create_subscription(
            Odometry,
            '/car_state/frenet/odom',
            self.car_state_frenet_cb,
            10)  # car frenet coordinates
        self.create_subscription(LaserScan, '/scan', self.scan_cb, 10)  # lidar scan

        if self.mode in self.STANDALONE_MODES:
            # These only need the centerline and the state estimate: no global-waypoint wait, Frenet
            # converter or L1 tuning parameters.
            self.create_timer(1 / self.rate, self.control_loop)
            self.get_logger().info("Controller ready")
            return

        # Block until relevant data is here
        self.wait_for_messages()

        # Init converter
        self.converter = FrenetConverter(self.waypoints[:, 0], self.waypoints[:, 1], self.waypoints[:, 2])

        # dyn params: registered before the declarations, so values overridden at launch reach the controllers too
        self.add_on_set_parameters_callback(self.controller_param_cb)

        if self.mode in ("STMPC", "KMPC"):
            self.init_mpc_controller()

        param_dicts = [{'name': 't_clip_min',
                        'default': self.l1_params["t_clip_min"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.5, step=0.01)])},
                       {'name': 't_clip_max',
                        'default': self.l1_params["t_clip_max"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=10.0, step=0.01)])},
                       {'name': 'm_l1',
                        'default': self.l1_params["m_l1"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.0, step=0.001)])},
                       {'name': 'q_l1',
                        'default': self.l1_params["q_l1"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=-1.0, to_value=1.0, step=0.001)])},
                       {'name': 'speed_lookahead',
                        'default': self.l1_params["speed_lookahead"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.0, step=0.01)])},
                       {'name': 'lat_err_coeff',
                        'default': self.l1_params["lat_err_coeff"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.0, step=0.01)])},
                       {'name': 'acc_scaler_for_steer',
                        'default': self.l1_params["acc_scaler_for_steer"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.5, step=0.01)])},
                       {'name': 'dec_scaler_for_steer',
                        'default': self.l1_params["dec_scaler_for_steer"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.5, step=0.01)])},
                       {'name': 'start_scale_speed',
                        'default': self.l1_params["start_scale_speed"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=10.0, step=0.01)])},
                       {'name': 'end_scale_speed',
                        'default': self.l1_params["end_scale_speed"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=10.0, step=0.01)])},
                       {'name': 'downscale_factor',
                        'default': self.l1_params["downscale_factor"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=0.5, step=0.01)])},
                       {'name': 'steer_boost_per_mps',
                        'default': self.l1_params["steer_boost_per_mps"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=0.5, step=0.01)])},
                       {'name': 'steer_boost_max',
                        'default': self.l1_params["steer_boost_max"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=1.0, to_value=2.0, step=0.01)])},
                       {'name': 'speed_lookahead_for_steer',
                        'default': self.l1_params["speed_lookahead_for_steer"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=0.2, step=0.01)])},
                       {'name': 'prioritize_dyn',
                        'default': self.prioritize_dyn,
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_BOOL)},
                       {'name': 'trailing_gap',
                        'default': self.l1_params["trailing_gap"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=3.0, step=0.1)])},
                       {'name': 'trailing_p_gain',
                        'default': self.l1_params["trailing_p_gain"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=3.0, step=0.01)])},
                       {'name': 'trailing_i_gain',
                        'default': self.l1_params["trailing_i_gain"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=0.5, step=0.001)])},
                       {'name': 'trailing_d_gain',
                        'default': self.l1_params["trailing_d_gain"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.0, step=0.01)])},
                       {'name': 'blind_trailing_speed',
                        'default': self.l1_params["blind_trailing_speed"],
                        'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[FloatingPointRange(from_value=0.0, to_value=3.0, step=0.01)])}]
        self.declare_dyn_parameters(param_dicts)

        # main loop
        self.create_timer(1 / self.rate, self.control_loop)

        self.get_logger().info("Controller ready")

    def wait_for_messages(self):
        self.get_logger().info('Controller Manager waiting for messages...')
        track_length_print = False
        waypoint_array_print = False
        state_print = False

        while not track_length_print or not waypoint_array_print or not state_print:
            rclpy.spin_once(self)
            if self.track_length is not None and not track_length_print:
                self.get_logger().info('Received track length')
                track_length_print = True
            if self.waypoint_array_in_map is not None and not waypoint_array_print:
                self.get_logger().info('Received waypoint array')
                waypoint_array_print = True
            if self.speed_now is not None and self.position_in_odom is not None and self.map_to_odom_yaw is not None and self.position_in_map_frenet is not None and not state_print:
                self.get_logger().info('Received car state messages')
                state_print = True

        self.get_logger().info('All required messages received. Continuing...')

    def declare_dyn_parameters(self, param_dicts):
        params = []
        for param_dict in param_dicts:
            param = self.declare_parameter(param_dict['name'], param_dict['default'], param_dict['descriptor'])
            params.append(param)
        return params

    def init_map_controller(self):

        # get l1 parameres
        stack_master_path = get_package_share_directory('stack_master')
        config_path = os.path.join(stack_master_path, 'config', self.racecar_version, 'l1_params.yaml')
        with open(config_path, 'r') as f:
            self.l1_params = yaml.safe_load(f)
            self.l1_params = self.l1_params['controller']['ros__parameters']

        self.create_subscription(Imu, '/sensors/imu/raw', self.imu_cb,
                                 10)  # acceleration subscriber for steer change
        self.acc_now = np.zeros(10)  # rolling buffer for acceleration

        self.map_controller = MAP_Controller(
            self.l1_params["t_clip_min"],
            self.l1_params["t_clip_max"],
            self.l1_params["m_l1"],
            self.l1_params["q_l1"],
            self.l1_params["speed_lookahead"],
            self.l1_params["lat_err_coeff"],
            self.l1_params["acc_scaler_for_steer"],
            self.l1_params["dec_scaler_for_steer"],
            self.l1_params["start_scale_speed"],
            self.l1_params["end_scale_speed"],
            self.l1_params["downscale_factor"],
            self.l1_params["steer_boost_per_mps"],
            self.l1_params["steer_boost_max"],
            self.l1_params["speed_lookahead_for_steer"],
            self.l1_params["prioritize_dyn"],
            self.l1_params["trailing_gap"],
            self.l1_params["trailing_p_gain"],
            self.l1_params["trailing_i_gain"],
            self.l1_params["trailing_d_gain"],
            self.l1_params["blind_trailing_speed"],
            self.rate,
            self.racecar_version,
            self.floor)

    def init_pp_controller(self):

        # get l1 parameres
        stack_master_path = get_package_share_directory('stack_master')
        config_path = os.path.join(stack_master_path, 'config', self.racecar_version, 'l1_params.yaml')
        with open(config_path, 'r') as f:
            self.l1_params = yaml.safe_load(f)
            self.l1_params = self.l1_params['controller']['ros__parameters']

        # get wheelbase
        config_path = os.path.join(stack_master_path, 'config', self.racecar_version, 'car_model.yaml')
        with open(config_path, 'r') as f:
            car_params = yaml.safe_load(f)
            self.wheelbase = car_params['lr'] + car_params['lf']

        self.create_subscription(Imu, '/sensors/imu/raw', self.imu_cb,
                                 10)  # acceleration subscriber for steer change
        self.acc_now = np.zeros(10)  # rolling buffer for acceleration

        self.pp_controller = PP_Controller(
            self.l1_params["t_clip_min"],
            self.l1_params["t_clip_max"],
            self.l1_params["m_l1"],
            self.l1_params["q_l1"],
            self.l1_params["speed_lookahead"],
            self.l1_params["lat_err_coeff"],
            self.l1_params["acc_scaler_for_steer"],
            self.l1_params["dec_scaler_for_steer"],
            self.l1_params["start_scale_speed"],
            self.l1_params["end_scale_speed"],
            self.l1_params["downscale_factor"],
            self.l1_params["steer_boost_per_mps"],
            self.l1_params["steer_boost_max"],
            self.l1_params["speed_lookahead_for_steer"],
            self.l1_params["prioritize_dyn"],
            self.l1_params["trailing_gap"],
            self.l1_params["trailing_p_gain"],
            self.l1_params["trailing_i_gain"],
            self.l1_params["trailing_d_gain"],
            self.l1_params["blind_trailing_speed"],
            self.rate,
            self.wheelbase)

    def init_mpc_controller(self):
        # imported here: only the MPC modes need acados
        from forza_config import TrailingConfig
        from forza_config_ros import load_car_config_ros, load_model_ros, load_pacejka_tire_config_ros
        from forzaeth_mpc.config import KMPCConfig, KMPCConfigDyn, STMPCConfig, STMPCConfigDyn

        car_config = load_car_config_ros(self.racecar_version)
        trailing_config = TrailingConfig(**{key: self.l1_params[key] for key in TrailingConfig.model_fields})

        # acados generates and compiles the solver into the working directory
        build_dir = os.path.expanduser(f'~/.ros/forzaeth_mpc/{self.mode}')
        os.makedirs(build_dir, exist_ok=True)
        os.chdir(build_dir)

        s, d = self.position_in_map_frenet[:2]
        pose_frenet = np.array([s, d, self.heading_to_track()])
        if self.mode == "STMPC":
            from forzaeth_mpc.stmpc import STMPC
            self.mpc_config = load_model_ros(STMPCConfig, self.racecar_version, 'single_track_mpc_params.yaml')
            dyn_config = load_model_ros(STMPCConfigDyn, 'DEFAULT', 'single_track_mpc_dyn_params.yaml')
            self.mpc_controller = STMPC(pose_frenet=pose_frenet,
                                        waypoints_data=self.waypoints_data,
                                        racecar_version=self.racecar_version,
                                        stmpc_config=self.mpc_config,
                                        car_config=car_config,
                                        tire_config=load_pacejka_tire_config_ros(self.racecar_version, self.floor),
                                        trailing_config=trailing_config,
                                        controller_frequency=self.rate,
                                        using_gokart=False)
            self.mpc_cost_pub = self.create_publisher(Float32, '/mpc_controller/horizon_cost', 10)
        else:
            from forzaeth_mpc.kmpc import Kinematic_MPC_Controller
            self.mpc_config = load_model_ros(KMPCConfig, self.racecar_version, 'kinematic_mpc_params.yaml')
            dyn_config = load_model_ros(KMPCConfigDyn, 'DEFAULT', 'kinematic_mpc_dyn_params.yaml')
            self.mpc_controller = Kinematic_MPC_Controller(waypoints_data=self.waypoints_data,
                                                           racecar_version=self.racecar_version,
                                                           kmpc_config=self.mpc_config,
                                                           car_config=car_config,
                                                           trailing_config=trailing_config)
        self.mpc_states_pub = self.create_publisher(Float32MultiArray, '/mpc_controller/states', 10)
        self.compute_time = 0.0

        # online tuning: the ranges of config/DEFAULT/*_mpc_dyn_params.yaml, the values of the car's config
        self.mpc_dyn_keys = list(type(dyn_config).model_fields)
        self.declare_dyn_parameters([
            {'name': key,
             'default': float(getattr(self.mpc_config, key)),
             'descriptor': ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE, floating_point_range=[
                 FloatingPointRange(from_value=float(low), to_value=float(high))])}
            for key, (low, high) in dyn_config.model_dump().items()])

    def heading_to_track(self):
        """Heading of the car relative to the global raceline at its arc length [rad]."""
        psi_track = np.interp(self.position_in_map_frenet[0], self.waypoints_s, self.waypoints_psi_unwrapped)
        return (self.position_in_odom[0, 2] + self.map_to_odom_yaw - psi_track + np.pi) % (2 * np.pi) - np.pi

    def init_ftg_controller(self):

        # TODO fix to work without alternative value
        self.state_machine_debug = get_remote_parameter(self, 'state_machine', 'debug')
        self.state_machine_safety_radius = get_remote_parameter(self, 'state_machine', 'safety_radius')
        self.state_machine_max_lidar_dist = get_remote_parameter(self, 'state_machine', 'max_lidar_dist')
        self.state_machine_max_speed = get_remote_parameter(self, 'state_machine', 'max_speed')
        self.state_machine_range_offset = get_remote_parameter(self, 'state_machine', 'range_offset')
        self.state_machine_track_width = get_remote_parameter(self, 'state_machine', 'track_width')

        self.get_logger().info(
            f"FTG Controller parameters: {self.state_machine_debug}, {self.state_machine_safety_radius}, {self.state_machine_max_lidar_dist}, {self.state_machine_max_speed}, {self.state_machine_range_offset}, {self.state_machine_track_width}")

        self.ftg_controller = FTG_Controller(
            mapping=self.mapping,
            debug=self.state_machine_debug,
            safety_radius=self.state_machine_safety_radius,
            max_lidar_dist=self.state_machine_max_lidar_dist,
            max_speed=self.state_machine_max_speed,
            range_offset=self.state_machine_range_offset,
            track_width=self.state_machine_track_width)

    def init_rl_controller(self):
        # torch is an optional dependency, so only import the RL code when this mode is selected.
        try:
            from controller.rl.rl_controller import RL_Controller
        except ImportError as e:
            raise RuntimeError("RL mode needs PyTorch, which the docker image installs (.install_utils/torch_setup.sh)") from e

        checkpoint = self.get_parameter_or('checkpoint', Parameter('checkpoint', value='')).value
        if not checkpoint:
            raise ValueError("parameter 'checkpoint' is required in RL mode")
        device = self.get_parameter_or('device', Parameter('device', value='cpu')).value
        direction = self.get_parameter_or('direction', Parameter('direction', value='ccw')).value
        self.rl_max_odom_age = self.get_parameter_or('max_odom_age_s', Parameter('max_odom_age_s', value=0.1)).value
        # The odometry is for base_link (the rear axle); the policy was trained on the CoG pose (l_r in f1tenth_car.toml).
        self.rl_cog_offset = self.get_parameter_or('cog_offset_m', Parameter('cog_offset_m', value=0.14766)).value

        self.rl_controller = RL_Controller(checkpoint, device, direction, self.get_logger())
        self.rate = self.rl_controller.control_hz
        self.odom_msg = None
        # The state estimate is in the odom frame but the centerline in map: Cartographer's map->odom bridges them.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # The centerline publisher is latched (global_trajectory_publisher publishes once with LATCHED_QOS), so the
        # subscription must be too: a volatile one never receives what was published before it connected.
        self.create_subscription(WpntArray, '/centerline_waypoints', self.centerline_cb, LATCHED_QOS)
        if self.rl_controller.observes_obstacles:
            self.rl_obstacles = None  # the tracker's last message
            self.rl_max_obstacle_age = self.get_parameter_or(
                'max_obstacle_age_s', Parameter('max_obstacle_age_s', value=0.3)).value
            self.create_subscription(WpntArray, '/global_waypoints', self.rl_raceline_cb, LATCHED_QOS)
            self.create_subscription(ObstacleArray, '/perception/obstacles', self.rl_obstacles_cb, 1)

    def init_mpc_parameters(self):
        """The MPC's model and margins from the car's file, then the launch's overrides (``mpc_<name>``).

        The file is progress_mpc's ``cars/<car>.toml`` of the car the solver was exported for, or ``mpc_car_file``
        if not ``default``. The overrides are the margins, penalties and cost weights (`progress_mpc.runtime.OCP`). The
        parameters then hold the values in use, with slider ranges for rqt_reconfigure, and a change applies while
        driving (``ros2 param set /controller mpc_wall_margin 0.18``, see ``controller_param_cb``).
        """
        from progress_mpc import runtime

        def param(name, default):
            return self.get_parameter_or(name, Parameter(name, value=default)).value

        mpc = self.progress_controller.mpc
        if not hasattr(mpc, 'set_parameters'):
            self.get_logger().warn("AC4MPC built before its runtime parameters: its model and margins are compiled in "
                                   "and the car file is not read; pull progress_mpc and rebuild")
            for name in runtime.OCP[1:]:  # nothing would read them: keep them out of rqt
                if self.has_parameter(f'mpc_{name}'):
                    self.undeclare_parameter(f'mpc_{name}')
            return
        path = param('mpc_car_file', 'default')
        path = str(runtime.car_file(mpc.car)) if path in ('', 'default') else path
        values = runtime.parameters_from_car_file(path, mpc.parameters)
        if param('mpc_raceline', False):
            if self.mode != "MPC":
                raise ValueError("mpc_raceline needs mode MPC: AC4MPC's critic values progress, not the raceline")
            values.update(runtime.RACELINE)
            self.get_logger().info("The MPC follows the raceline of /global_waypoints_scaled at its model's speeds")
        self.progress_controller.set_raceline_speed_scale(float(param('mpc_raceline_speed', 1.0)))
        overrides = {name: param(f'mpc_{name}', -1.0) for name in runtime.OCP[1:]}
        values.update({name: float(value) for name, value in overrides.items() if value >= 0.0})
        runtime.check(values)
        self.progress_controller.set_parameters(values)
        self.mpc_runtime_names = set(runtime.OCP[1:])
        self.get_logger().info(f"MPC model and margins from {path}: " + ", ".join(
            f"{name} {values[name]:g}" for name in runtime.OCP[1:]) + (
            " (overridden by the launch: " + ", ".join(n for n, v in overrides.items() if v >= 0.0) + ")"
            if any(v >= 0.0 for v in overrides.values()) else ""))
        self.declare_mpc_sliders({name: values[name] for name in runtime.OCP[1:]})
        # The standalone modes return from __init__ before its registration: without this, a value set while driving
        # would only be stored. Registered after the declarations, which would otherwise call it with the start-up values.
        self.add_on_set_parameters_callback(self.controller_param_cb)

    def declare_mpc_sliders(self, values):
        """Declares ``mpc_<name>`` with the value in use and a slider range, in place of the launch's -1 placeholder.

        A parameter's range can only be given when it is declared, so the launch's undescribed one is replaced.
        """
        for name, value in values.items():
            low, high = self.MPC_SLIDERS.get(name, (0.0, 4.0 * value or 1.0))
            low, high = min(low, value), max(high, value)
            full = f'mpc_{name}'
            if self.has_parameter(full):
                self.undeclare_parameter(full)
            self.declare_parameter(full, float(value), ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description=f"progress MPC {name}; applies from the next control step (start-up: car file, launch)",
                floating_point_range=[FloatingPointRange(from_value=float(low), to_value=float(high), step=0.0)]),
                ignore_override=True)

    def init_mpc_recovery(self):
        """Turns on the MPC's multi-point turn (reverse and forward arcs) if ``mpc_recovery`` is set.

        Off by default: the car backs up on its own, from the map alone. It needs the wheelbase and the steering gain
        (road-wheel angle per unit of command) of the car the MPC was exported for, which have no defaults so that a wrong
        steering model can never be assumed: with either missing the maneuver stays off. For NUC7: 0.258 and 1.158.
        """
        def param(name, default):
            return self.get_parameter_or(name, Parameter(name, value=default)).value

        if not param('mpc_recovery', False):
            return
        wheelbase, steer_gain = param('mpc_recovery_wheelbase_m', 0.0), param('mpc_recovery_steer_gain', 0.0)
        if wheelbase <= 0.0 or steer_gain <= 0.0:
            self.get_logger().error("mpc_recovery needs mpc_recovery_wheelbase_m and mpc_recovery_steer_gain; it stays off")
            return
        self.progress_controller.configure_recovery(
            wheelbase, steer_gain, radius=param('mpc_recovery_radius_m', 0.0) or None,
            speed=param('mpc_recovery_speed_mps', 0.4), clearance=param('mpc_recovery_clearance_m', 0.06),
            steer_asymmetry=param('mpc_recovery_steer_asymmetry', 0.0))
        self.get_logger().info("MPC recovery on: the car reverses and turns when it stands inside the track margin")

    def make_ac4mpc_planner(self):
        """The AC4MPC solver from the ``ac4mpc_*`` parameters.

        ``ac4mpc_policy`` (the exported TorchScript) is required, except in ``ac4mpc_mode`` ``vanilla``, which solves the
        same OCP without the actor and the critic.
        """
        from controller.mpc.mpc_controller import make_ac4mpc

        def param(name, default):
            return self.get_parameter_or(name, Parameter(name, value=default)).value

        mode = param('ac4mpc_mode', 'full')
        policy = '' if mode == 'vanilla' else param('ac4mpc_policy', '')
        if mode != 'vanilla' and not policy:
            raise ValueError("parameter 'ac4mpc_policy' (the TorchScript policy from export_policy.py) is required in "
                             "AC4MPC mode")
        planner = make_ac4mpc(
            policy, mode=mode, value_weight=param('ac4mpc_value_weight', 0.2),
            reinit_period=param('ac4mpc_reinit_period', 5), eval_correction=param('ac4mpc_eval_correction', 0.0),
            eval_rollout=param('ac4mpc_eval_rollout', 0), threads=param('ac4mpc_threads', True),
            torch_threads=param('ac4mpc_torch_threads', 1),
            reseed_from_previous=param('ac4mpc_reseed_from_previous', False),
            rti_iterations=param('mpc_rti_iterations', 1))
        self.get_logger().info(f"AC4MPC {mode} with {policy}" if policy else f"AC4MPC {mode}: no policy")
        return planner

    def init_critic_learning(self):
        """Records the AC4MPC stream and/or learns its critic online if ``ac4mpc_learning`` is ``record``/``online``/``both``.

        The reward, the crash and the guards are described in ``controller/mpc/critic_learning.py``; the ``ac4mpc_td_*``
        parameters are the learner's settings. Off (the default) changes nothing.
        """
        def param(name, default):
            return self.get_parameter_or(name, Parameter(name, value=default)).value

        mode = param('ac4mpc_learning', 'off')
        if mode in ('off', False):  # launch reads an unquoted `off` as YAML, which makes it the boolean False
            return
        if param('ac4mpc_mode', 'full') == 'vanilla':
            raise ValueError("ac4mpc_learning needs a critic: ac4mpc_mode 'vanilla' has none")
        learner = {'lr': param('ac4mpc_td_lr', 3e-6), 'n_step': param('ac4mpc_td_n_step', 10),
                   'max_drift': param('ac4mpc_td_max_drift', 0.1),
                   'rollback_factor': param('ac4mpc_td_rollback_factor', 3.0),
                   'jacobian_coef': param('ac4mpc_td_jacobian_coef', 0.0),
                   'max_updates_per_second': param('ac4mpc_td_max_updates_per_second', 20.0)}
        self.progress_controller.configure_critic_learning(
            param('ac4mpc_policy', ''), mode=mode, record_dir=param('ac4mpc_learning_dir', '~/ac4mpc_learning'),
            learner_config=learner, logger=self.get_logger())
        self.get_logger().warn(f"AC4MPC critic learning: {mode} (the critic's weights {'change' if mode != 'record' else 'stay'} "
                               "while driving)")

    def init_residual_learning(self):
        """Learns the error of the MPC's vehicle model while driving if ``mpc_residual_learning`` is ``shadow``/``drive``.

        From the wheel speed and the gyro, not the EKF: that one runs the same model and hides part of its error.
        """
        mode = self.get_parameter_or(
            'mpc_residual_learning', Parameter('mpc_residual_learning', value='off')).value
        if mode in ('off', False):  # launch reads an unquoted `off` as YAML, which makes it the boolean False
            return
        if mode not in ('shadow', 'drive'):
            raise ValueError(f"mpc_residual_learning must be 'off', 'shadow' or 'drive', got {mode!r}")
        self.progress_controller.configure_residual_learning(drive=mode == 'drive')
        self.create_subscription(Odometry, '/odom', self.wheel_speed_cb, 10)
        self.create_subscription(Imu, '/imu', self.gyro_cb, 50)
        self.get_logger().warn(f"MPC residual learning: {mode} (the MPC's model "
                               f"{'changes while driving' if mode == 'drive' else 'stays the car file'})")

    def init_progress_controller(self, ac4mpc=False):
        from controller.mpc.mpc_controller import MPC_Controller, check_solver_car

        direction = self.get_parameter_or('direction', Parameter('direction', value='ccw')).value
        self.rl_max_odom_age = self.get_parameter_or('max_odom_age_s', Parameter('max_odom_age_s', value=0.1)).value
        # SQP-RTI iterations per step (1: plain RTI); later ones refine the plan, a failed one keeps the previous.
        self.mpc_rti_iterations = self.get_parameter_or(
            'mpc_rti_iterations', Parameter('mpc_rti_iterations', value=1)).value
        # The smallest speed command that turns the motor; the MPC's commands between stopping and it are raised to it.
        mpc_min_speed = self.get_parameter_or('mpc_min_speed_mps', Parameter('mpc_min_speed_mps', value=0.3)).value
        self.progress_controller = MPC_Controller(direction, self.get_logger(),
                                             planner=self.make_ac4mpc_planner() if ac4mpc else None,
                                             rti_iterations=self.mpc_rti_iterations, min_speed=mpc_min_speed)
        self.get_logger().info(check_solver_car(self.progress_controller.mpc, self.racecar_version)
                               + f", {self.mpc_rti_iterations} SQP-RTI iteration(s) per step, "
                               f"speed commands below {mpc_min_speed} m/s raised to it")
        # The state the MPC receives is older than the moment its command starts to act: the estimator's lag (measured
        # 6 to 15 ms), the message's age when the cycle starts (measured, from its stamp) and the solve. Moving the state
        # forward by that removed the last crashes in the sim and raised the progress by 10 % (docs/track_clearance.md).
        self.mpc_latency_comp = self.get_parameter_or('mpc_latency_comp', Parameter('mpc_latency_comp', value=True)).value
        self.mpc_state_lag = self.get_parameter_or('mpc_state_lag_s', Parameter('mpc_state_lag_s', value=0.012)).value
        self.mpc_compute_lag = self.get_parameter_or('mpc_compute_lag_s', Parameter('mpc_compute_lag_s', value=0.0075)).value
        # The compute lag follows the measured solve time (smoothed), plus the time to apply the command; at the usual
        # 6.3 ms solve it equals the fixed 7.5 ms above, which is used until a solve has been timed or with the switch off.
        self.mpc_compute_lag_adaptive = self.get_parameter_or(
            'mpc_compute_lag_adaptive', Parameter('mpc_compute_lag_adaptive', value=True)).value
        self.mpc_apply_lag = self.get_parameter_or('mpc_apply_lag_s', Parameter('mpc_apply_lag_s', value=0.0012)).value
        prediction = self.get_parameter_or(
            'mpc_delay_prediction', Parameter('mpc_delay_prediction', value='constant_velocity')).value
        if prediction not in ('constant_velocity', 'model'):
            raise ValueError(f"mpc_delay_prediction must be 'constant_velocity' or 'model', got {prediction!r}")
        if prediction == 'model':
            self.progress_controller.use_model_delay_prediction()
        self.get_logger().info(f"MPC delay prediction: {prediction}")
        self.init_mpc_parameters()
        self.init_residual_learning()
        self.init_mpc_recovery()
        if ac4mpc:
            self.init_critic_learning()
        self.rate = self.progress_controller.control_hz
        # The MPC's state is at the centre of gravity; the odometry is for base_link (the rear axle).
        self.mpc_cog_offset = self.get_parameter_or(
            'cog_offset_m', Parameter('cog_offset_m', value=self.progress_controller.cog_offset)).value
        self.odom_msg = None
        self.applied_cmd = None  # latest (steer, speed, receive time) the actuation manager reported
        # The state estimate is in the odom frame but the centerline in map: Cartographer's map->odom bridges them.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Latched, like the publisher (see init_rl_controller).
        self.create_subscription(WpntArray, '/centerline_waypoints', self.mpc_centerline_cb, LATCHED_QOS)
        # The raceline with the sector tuner's speeds, which STMPC follows too (through the state machine). Only read by the
        # solver with q_line or q_speed above 0 (`mpc_raceline`); republished when the scaling changes.
        self.create_subscription(WpntArray, '/global_waypoints_scaled', self.mpc_raceline_cb, LATCHED_QOS)
        # The rate-limited command the car actually received: the MPC's rate-limit anchor and steering history.
        self.create_subscription(AckermannDriveStamped, '/ackermann_cmd_applied', self.applied_cmd_cb, 1)
        # The map-frame estimate counts the times it stepped (its correction was set from a SLAM pose); the plan
        # lives in the old frame, so it is dropped. Latched, so the first value is only a baseline.
        self.estimate_jumps = None
        self.create_subscription(
            UInt32, '/state_estimation/odom_map_jumps', self.estimate_jumps_cb,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.odom_age = 0.0
        self.diag_pub = self.create_publisher(DiagnosticArray, '/controller/diagnostics', 10)
        self.mpc_markers_pub = self.create_publisher(MarkerArray, '/controller/mpc/markers', 1)
        self.mpc_envelope_pub = self.create_publisher(MarkerArray, '/controller/mpc/envelope', LATCHED_QOS)
        self.create_timer(0.1, self.publish_mpc_diagnostics)

    #############
    # CALLBACKS #
    #############

    def wheel_speed_cb(self, msg: Odometry):
        self.progress_controller.residual.measured_speed(
            rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9, msg.twist.twist.linear.x)

    def gyro_cb(self, msg: Imu):
        self.progress_controller.residual.measured_yaw_rate(
            rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9, msg.angular_velocity.z)

    def estimate_jumps_cb(self, msg: UInt32):
        if self.estimate_jumps is not None and msg.data != self.estimate_jumps:
            self.get_logger().warn("State estimate jumped; dropping the MPC plan")
            self.progress_controller.estimate_jumped()
        self.estimate_jumps = msg.data

    def publish_mpc_diagnostics(self):
        """Solver timing, constraint slack and the plan's one-step prediction error on /controller/diagnostics (10 Hz)."""
        values = self.progress_controller.diagnostics()
        level, message = self.progress_controller.verdict(values)
        status = DiagnosticStatus()
        status.level = {'ok': DiagnosticStatus.OK, 'warn': DiagnosticStatus.WARN, 'error': DiagnosticStatus.ERROR}[level]
        status.name = 'mpc'
        status.message = message
        status.hardware_id = 'controller'
        status.values = [KeyValue(key=k, value=f'{v:.6g}') for k, v in values.items()]
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.status = [status]
        self.diag_pub.publish(msg)

    def mpc_centerline_cb(self, data: WpntArray):
        if self.progress_controller.has_track or not data.wpnts:
            return
        self.progress_controller.set_centerline(
            [(w.x_m, w.y_m) for w in data.wpnts], [w.d_left for w in data.wpnts], [w.d_right for w in data.wpnts])
        self.get_logger().info(f"Received centerline with {len(data.wpnts)} points")
        self.publish_mpc_envelope()

    def mpc_raceline_cb(self, data: WpntArray):
        if data.wpnts:
            self.progress_controller.set_raceline([(w.x_m, w.y_m) for w in data.wpnts], [w.vx_mps for w in data.wpnts])

    def publish_mpc_envelope(self):
        """The track limits the MPC actually enforces, for RViz: the track narrowed by the collision radius and margin.

        The solver keeps the centre of gravity of every horizon point between these two lines; a plan that touches
        them is at its constraint, and one outside is using the soft constraint's slack.
        """
        edges = self.progress_controller.envelope()
        if edges is None:
            return
        markers = []
        styles = (('left', edges[0], (1.0, 0.45, 0.0)), ('right', edges[1], (1.0, 0.0, 0.3)))
        for marker_id, (_, edge, color) in enumerate(styles):
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
            m.ns, m.id, m.type, m.action = 'mpc_envelope', marker_id, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 0.03
            m.color.r, m.color.g, m.color.b, m.color.a = (*color, 1.0)
            m.points = [Point(x=float(px), y=float(py), z=0.03) for px, py in (*edge, edge[0])]  # closed loop
            markers.append(m)
        self.mpc_envelope_pub.publish(MarkerArray(markers=markers))

    def applied_cmd_cb(self, data: AckermannDriveStamped):
        self.applied_cmd = (data.drive.steering_angle, data.drive.speed, self.get_clock().now())

    def centerline_cb(self, data: WpntArray):
        if self.rl_controller.centerline is not None or not data.wpnts:
            return
        self.rl_controller.set_centerline(
            [(w.x_m, w.y_m) for w in data.wpnts], [w.d_left for w in data.wpnts], [w.d_right for w in data.wpnts])
        self.get_logger().info(f"Received centerline with {len(data.wpnts)} points")

    def rl_raceline_cb(self, data: WpntArray):
        # The first one only, as the tracker does: its s and d stay relative to that.
        if self.rl_controller.raceline is None and data.wpnts:
            self.rl_controller.set_raceline(FrenetConverter(
                np.array([w.x_m for w in data.wpnts]), np.array([w.y_m for w in data.wpnts]),
                np.array([w.psi_rad for w in data.wpnts])))

    def rl_obstacles_cb(self, data: ObstacleArray):
        self.rl_obstacles = data

    def tracked_obstacles(self):
        """The tracker's obstacles as (s, d, size, vs, vd) rows, or None while it or its raceline is missing or stale.

        The stamp is the detector's, so it also ages when only the detector stops, but not when the lidar does. An empty
        list is a free track.
        """
        if self.rl_controller.obstacle_observer is None or self.rl_obstacles is None:
            self.get_logger().warn("The policy observes obstacles, but /global_waypoints or /perception/obstacles is "
                                   "missing; not driving", throttle_duration_sec=2.0)
            return None
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(self.rl_obstacles.header.stamp)).nanoseconds * 1e-9
        if age > self.rl_max_obstacle_age:
            self.get_logger().warn(f"Stale obstacles ({age:.2f}s old); not driving", throttle_duration_sec=1.0)
            return None
        return [(o.s_center, o.d_center, o.size, o.vs, o.vd) for o in self.rl_obstacles.obstacles
                if not o.is_actually_a_gap]

    def controller_param_cb(self, params: List[Parameter]) -> SetParametersResult:
        """
        Applies the changed parameters to the active controller. Called before the values are stored, also on
        declaration: read them from params, not get_parameter().
        """
        for param in params:
            if param.name.removeprefix('mpc_') in getattr(self, 'mpc_runtime_names', ()) and param.value >= 0.0:
                # the progress MPC's margins, penalties and weights (declared with their range in declare_mpc_sliders)
                try:
                    self.progress_controller.set_parameters({param.name.removeprefix('mpc_'): float(param.value)})
                except ValueError as e:
                    return SetParametersResult(successful=False, reason=str(e))
                self.get_logger().info(f"MPC {param.name.removeprefix('mpc_')} = {param.value:g}")
                continue
            if param.name == 'mpc_raceline_speed' and hasattr(self, 'progress_controller'):
                try:
                    self.progress_controller.set_raceline_speed_scale(float(param.value))
                except ValueError as e:
                    return SetParametersResult(successful=False, reason=str(e))
                continue
            if param.name in getattr(self, 'mpc_dyn_keys', ()):
                # the MPCs read their config every cycle
                setattr(self.mpc_config, param.name, param.value)
                continue
            # MAP is also the MPCs' fallback; the L1 parameter names match the controllers' attributes
            for ctrl in (getattr(self, 'map_controller', None), getattr(self, 'pp_controller', None)):
                if ctrl is not None and hasattr(ctrl, param.name):
                    setattr(ctrl, param.name, param.value)
        return SetParametersResult(successful=True)

    def scan_cb(self, data: LaserScan):
        self.scan = data

    def track_length_cb(self, data: WpntArray):
        self.track_length = data.wpnts[-1].s_m
        self.waypoints = np.array([[wpnt.x_m, wpnt.y_m, wpnt.psi_rad] for wpnt in data.wpnts])
        self.waypoints_s = np.array([wpnt.s_m for wpnt in data.wpnts])
        self.waypoints_psi_unwrapped = np.unwrap(self.waypoints[:, 2])
        # the MPCs' track: x, y, vx, kappa, s, d_left, d_right
        self.waypoints_data = np.array([[wpnt.x_m, wpnt.y_m, wpnt.vx_mps, wpnt.kappa_radpm, wpnt.s_m,
                                         wpnt.d_left, wpnt.d_right] for wpnt in data.wpnts])

    def obstacle_cb(self, data: ObstacleArray):
        if len(data.obstacles) > 0 and \
                self.position_in_map_frenet is not None and len(self.position_in_map_frenet) and \
                self.track_length is not None:

            self.opponent_s = None
            static_flag = False  # If we have a Static and a Dynamic obstacle we prefer the dynamic
            closest_opp = self.track_length
            for obstacle in data.obstacles:
                opponent_dist = (obstacle.s_start - self.position_in_map_frenet[0]) % self.track_length
                if opponent_dist < closest_opp or (static_flag and not obstacle.is_static):
                    closest_opp = opponent_dist
                    opponent_static = obstacle.is_static
                    opponent_s = obstacle.s_center
                    opponent_d = obstacle.d_center
                    opponent_vs = obstacle.vs
                    opponent_visible = obstacle.is_visible
                    if opponent_static:
                        static_flag = self.prioritize_dyn  # Chosen Obstacle is static
                    else:
                        static_flag = False  # Chosen obstacle is dynamic
                    self.opponent = [opponent_s, opponent_d, opponent_vs, opponent_static, opponent_visible]
        else:
            self.opponent = None

    def odom_cb(self, data: Odometry):
        if self.mode in self.STANDALONE_MODES:
            self.odom_msg = data
            return
        # the controllers work in the odom frame, like the local waypoints
        self.speed_now = data.twist.twist.linear.x
        self.vel_y = data.twist.twist.linear.y
        self.yaw_rate = data.twist.twist.angular.z
        x = data.pose.pose.position.x
        y = data.pose.pose.position.y
        rot = Rotation.from_quat([data.pose.pose.orientation.x, data.pose.pose.orientation.y,
                                    data.pose.pose.orientation.z, data.pose.pose.orientation.w])
        rot_euler = rot.as_euler('xyz', degrees=False)
        theta = rot_euler[2]
        self.position_in_odom = np.array([x, y, theta])[np.newaxis]
        try:
            q = self.tf_buffer.lookup_transform('map', data.header.frame_id, rclpy.time.Time()).transform.rotation
            self.map_to_odom_yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler('xyz', degrees=False)[2]
        except Exception as e:
            self.get_logger().warn(f"map->{data.header.frame_id} lookup failed: {e}", throttle_duration_sec=1.0)

    def local_waypoint_cb(self, data: WpntArray):
        # x, y, vx, d (the MPCs' overtake offset), s, kappa, psi, ax
        self.waypoint_array_in_map = np.array([[wpnt.x_m, wpnt.y_m, wpnt.vx_mps, wpnt.d_m, wpnt.s_m, wpnt.kappa_radpm,
                                                wpnt.psi_rad, wpnt.ax_mps2] for wpnt in data.wpnts])
        self.waypoint_safety_counter = 0

    def imu_cb(self, data):
        # save acceleration in a rolling buffer
        self.acc_now[1:] = self.acc_now[:-1]
        self.acc_now[0] = data.linear_acceleration.x

    def car_state_frenet_cb(self, data: Odometry):
        s = data.pose.pose.position.x
        d = data.pose.pose.position.y
        vs = data.twist.twist.linear.x
        vd = data.twist.twist.linear.y
        self.position_in_map_frenet = np.array([s, d, vs, vd])

    def state_cb(self, data):
        self.state = data.data

    def map_cycle(self):
        speed, acceleration, jerk, steering_angle, L1_point, L1_distance, idx_nearest_waypoint = self.map_controller.main_loop(self.state,
                                                                                                                               self.position_in_odom,
                                                                                                                               self.waypoint_array_in_map,
                                                                                                                               self.speed_now,
                                                                                                                               self.opponent,
                                                                                                                               self.position_in_map_frenet,
                                                                                                                               self.acc_now,
                                                                                                                               self.track_length)
        self.set_lookahead_marker(L1_point, 100)
        self.visualize_steering(steering_angle)
        self.visualize_trailing_opponent()
        self.l1_pub.publish(Point(x=float(idx_nearest_waypoint), y=L1_distance))

        self.waypoint_safety_counter += 1
        if self.waypoint_safety_counter >= self.rate / self.state_machine_rate * 10:  # we can use the same waypoints for 5 cycles
            self.get_logger().warning("[controller_manager] Received no local wpnts. STOPPING!!")
            speed = 0.0
            steering_angle = 0.0
        self.map_controller.flag1 = False

        # Publish PID data of the Trailing controller for tuning
        if self.map_controller.flag1:
            pid_msg = self.create_pid_msg(self.map_controller.gap_should,
                                          self.map_controller.gap,
                                          self.map_controller.gap_error,
                                          self.map_controller.v_diff,
                                          self.map_controller.i_gap,
                                          self.map_controller.trailing_command)
            self.gap_data.publish(pid_msg)

        return speed, steering_angle

    def pp_cycle(self):
        speed, acceleration, jerk, steering_angle, L1_point, L1_distance, idx_nearest_waypoint = self.pp_controller.main_loop(self.state,
                                                                                                                              self.position_in_odom,
                                                                                                                              self.waypoint_array_in_map,
                                                                                                                              self.speed_now,
                                                                                                                              self.opponent,
                                                                                                                              self.position_in_map_frenet,
                                                                                                                              self.acc_now,
                                                                                                                              self.track_length)
        self.set_lookahead_marker(L1_point, 100)
        self.visualize_steering(steering_angle)
        self.visualize_trailing_opponent()
        self.l1_pub.publish(Point(x=float(idx_nearest_waypoint), y=L1_distance))

        self.waypoint_safety_counter += 1
        if self.waypoint_safety_counter >= self.rate / self.state_machine_rate * 10:  # we can use the same waypoints for 5 cycles
            self.get_logger().warning("[controller_manager] Received no local wpnts. STOPPING!!")
            speed = 0.0
            steering_angle = 0.0
        self.pp_controller.flag1 = False

        # Publish PID data of the Trailing controller for tuning
        if self.pp_controller.flag1:
            pid_msg = self.create_pid_msg(self.pp_controller.gap_should,
                                          self.pp_controller.gap,
                                          self.pp_controller.gap_error,
                                          self.pp_controller.v_diff,
                                          self.pp_controller.i_gap,
                                          self.pp_controller.trailing_command)
            self.gap_data.publish(pid_msg)
        return speed, steering_angle

    def ftg_cycle(self):
        speed, steer = self.ftg_controller.process_lidar(self.scan.ranges)
        self.get_logger().warning("[STATE MACHINE] FTGONLY!!!")
        return speed, steer

    def odom_in_map(self):
        """The latest odometry as (x, y, yaw, twist) in the map frame, or None while it is missing or stale."""
        if self.odom_msg is None:
            self.get_logger().warn(f"No odometry on {self.odom_topic} yet; not driving", throttle_duration_sec=2.0)
            return None
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(self.odom_msg.header.stamp)).nanoseconds * 1e-9
        self.odom_age = age
        if age > self.rl_max_odom_age:
            self.get_logger().warn(f"Stale odometry ({age:.2f}s old); not driving", throttle_duration_sec=1.0)
            return None

        pose, twist = self.odom_msg.pose.pose, self.odom_msg.twist.twist
        q = pose.orientation
        x, y = pose.position.x, pose.position.y
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        frame = self.odom_msg.header.frame_id
        if frame and frame != 'map':
            try:
                t = self.tf_buffer.lookup_transform('map', frame, rclpy.time.Time()).transform
            except TransformException as e:
                self.get_logger().warn(f"No map->{frame} transform yet; not driving: {e}", throttle_duration_sec=1.0)
                return None
            r = t.rotation
            frame_yaw = math.atan2(2.0 * (r.w * r.z + r.x * r.y), 1.0 - 2.0 * (r.y * r.y + r.z * r.z))
            x, y, yaw = pose_in_frame(x, y, yaw, t.translation.x, t.translation.y, frame_yaw)
        return x, y, yaw, twist

    def rl_cycle(self):
        """Returns (speed, steer), or None while the centerline/odometry are missing or stale."""
        if self.rl_controller.centerline is None:
            self.get_logger().warn("No centerline yet on /centerline_waypoints; not driving", throttle_duration_sec=2.0)
            return None
        state = self.odom_in_map()
        if state is None:
            return None
        x, y, yaw, twist = state
        x += self.rl_cog_offset * math.cos(yaw)
        y += self.rl_cog_offset * math.sin(yaw)
        obstacles = self.tracked_obstacles() if self.rl_controller.observes_obstacles else ()
        if obstacles is None:
            return None
        return self.rl_controller.main_loop(x, y, yaw, twist.linear.x, twist.angular.z, obstacles)

    def progress_cycle(self):
        """Returns (speed, steer), or None while the centerline/raceline/odometry are missing or stale."""
        missing = self.progress_controller.missing()
        if missing is not None:
            topic = {'centerline': '/centerline_waypoints', 'raceline': '/global_waypoints_scaled'}[missing]
            self.get_logger().warn(f"No usable {missing} yet on {topic}; not driving", throttle_duration_sec=2.0)
            return None
        state = self.odom_in_map()
        if state is None:
            self.progress_controller.reset()  # the command history no longer matches what the car did
            return None
        x, y, yaw, twist = state
        self.progress_controller.note_odom_age(self.odom_age)
        # The EKF's velocity is that of base_link, so its sideways part is the CoG's minus l_r * yaw_rate.
        x, y, vy = base_link_to_cog(x, y, yaw, twist.linear.y, twist.angular.z, self.mpc_cog_offset)
        # The command issued last cycle has now been applied for one period.
        if self.progress_controller.last_cmd is not None:
            steer, speed = self.progress_controller.last_cmd
            if self.applied_cmd is not None and (self.get_clock().now() - self.applied_cmd[2]).nanoseconds * 1e-9 < 0.2:
                steer, speed = self.applied_cmd[:2]
            self.progress_controller.report_applied(steer, speed)
        vx, yaw_rate = twist.linear.x, twist.angular.z
        compute_lag = self.mpc_compute_lag
        if self.mpc_compute_lag_adaptive:
            compute_lag = self.progress_controller.compute_lag(self.mpc_apply_lag, self.mpc_compute_lag)
        self.progress_controller.learn_residual(self.get_clock().now().nanoseconds * 1e-9 + compute_lag, vy)
        if self.mpc_latency_comp:  # after the report: the model prediction holds the command applied last
            lag = self.mpc_state_lag + min(max(self.odom_age, 0.0), self.rl_max_odom_age) + compute_lag
            x, y, yaw, vx, vy, yaw_rate = self.progress_controller.advance_state(x, y, yaw, vx, vy, yaw_rate, lag)
        speed, steer = self.progress_controller.main_loop(x, y, yaw, vx, vy, yaw_rate)
        self.publish_mpc_markers(x, y, yaw, vx, speed, steer)
        return speed, steer

    def publish_mpc_markers(self, x, y, yaw, vx, speed, steer):
        """What the MPC sees, for RViz: its predicted path, the state it was given and the command it chose.

        The arrow is the centre-of-gravity state handed to the solver; if it is not on the car, the estimate or a frame
        is off. The line is the horizon, drawn from that state, with a dot every 5 stages.
        """
        stamp = self.get_clock().now().to_msg()
        lifetime = Duration(seconds=0.2).to_msg()

        def marker(marker_id, ns, kind):
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.ns, m.id, m.type, m.action = ns, marker_id, kind, Marker.ADD
            m.lifetime = lifetime
            m.pose.orientation.w = 1.0
            return m

        plan = self.progress_controller.plan_xy()
        horizon = marker(0, 'mpc_horizon', Marker.LINE_STRIP)
        horizon.scale.x = 0.04
        horizon.color.r, horizon.color.g, horizon.color.b, horizon.color.a = 0.1, 0.9, 0.2, 1.0
        horizon.points = [Point(x=float(px), y=float(py), z=0.05) for px, py in plan]
        stages = marker(1, 'mpc_horizon', Marker.SPHERE_LIST)
        stages.scale.x = stages.scale.y = stages.scale.z = 0.09
        stages.color.r, stages.color.g, stages.color.b, stages.color.a = 0.0, 0.6, 1.0, 1.0
        stages.points = [Point(x=float(px), y=float(py), z=0.05) for px, py in plan[::5]]

        state = marker(2, 'mpc_state', Marker.ARROW)
        state.scale.x, state.scale.y, state.scale.z = 0.5, 0.06, 0.06
        state.color.r, state.color.g, state.color.b, state.color.a = 1.0, 0.5, 0.0, 1.0
        state.pose.position.x, state.pose.position.y, state.pose.position.z = float(x), float(y), 0.1
        state.pose.orientation.z, state.pose.orientation.w = math.sin(0.5 * yaw), math.cos(0.5 * yaw)

        d = self.progress_controller
        text = marker(3, 'mpc_text', Marker.TEXT_VIEW_FACING)
        text.scale.z = 0.18
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0
        text.pose.position.x, text.pose.position.y, text.pose.position.z = float(x), float(y), 0.6
        text.text = (f"v {vx:.2f} -> {speed:.2f} m/s\nsteer {steer:+.3f} rad\n"
                     f"lateral {d.lateral_error:+.2f} m  odom {1e3 * self.odom_age:.0f} ms\n"
                     f"solve {1e3 * d.mpc.stats['solve_seconds']:.1f} ms"
                     + (f"  {d.mpc.stats['candidate']}" if 'candidate' in d.mpc.stats else ""))
        self.mpc_markers_pub.publish(MarkerArray(markers=[horizon, stages, state, text]))

    def mpc_cycle(self):
        start = time.perf_counter()
        if self.mode == "STMPC":
            speed, acceleration, jerk, steering_angle, states, status = self.mpc_controller.main_loop(
                self.state, self.position_in_odom, self.waypoint_array_in_map, self.speed_now, self.opponent,
                self.position_in_map_frenet, self.heading_to_track(), np.array([self.vel_y, self.yaw_rate]),
                self.track_length, self.compute_time, False)
            if status not in (0, 2):
                self.get_logger().warning(f"STMPC solver status {status}, falling back to MAP", throttle_duration_sec=1.0)
                speed, steering_angle = self.map_cycle()
                self.waypoint_safety_counter -= 1  # map_cycle() already counted this cycle
                acceleration, jerk = 0.0, 0.0
            else:
                self.mpc_cost_pub.publish(Float32(data=float(self.mpc_controller.acados_solver.get_cost())))
        else:
            speed, acceleration, jerk, steering_angle, states = self.mpc_controller.main_loop(
                self.state, self.position_in_odom, self.waypoint_array_in_map, self.speed_now, self.opponent,
                self.position_in_map_frenet, self.heading_to_track(), self.acc_now, self.track_length,
                self.compute_time)
        if states is not None:
            self.mpc_states_pub.publish(Float32MultiArray(data=np.asarray(states, dtype=np.float32).ravel().tolist()))
        self.visualize_steering(steering_angle)

        self.waypoint_safety_counter += 1
        if self.waypoint_safety_counter >= self.rate / self.state_machine_rate * 10:
            self.get_logger().warning("[controller_manager] Received no local wpnts. STOPPING!!")
            speed, acceleration, jerk, steering_angle = 0.0, 0.0, 0.0, 0.0
        self.compute_time = time.perf_counter() - start
        return speed, acceleration, jerk, steering_angle

    def create_pid_msg(self, should, actual, error, d_value, i_value, input):
        pid_msg = PidData()
        pid_msg.header.stamp = self.get_clock().now().to_msg()
        pid_msg.should = should
        pid_msg.actual = actual
        pid_msg.error = error
        pid_msg.d_value = d_value
        pid_msg.i_value = i_value
        pid_msg.input = input
        return pid_msg

    #############
    # MAIN LOOP #
    #############
    def control_loop(self):
        acceleration, jerk = 0.0, 0.0
        if self.mode == "MAP":
            speed, steer = self.map_cycle()
        elif self.mode == "PP":
            speed, steer = self.pp_cycle()
        elif self.mode == "FTG":
            speed, steer = self.ftg_cycle()
        elif self.mode == "RL":
            cmd = self.rl_cycle()
            if cmd is None:
                return
            speed, steer = cmd
        elif self.mode in ("MPC", "AC4MPC"):
            cmd = self.progress_cycle()
            if cmd is None:
                return
            speed, steer = cmd
        elif self.mode in ("STMPC", "KMPC"):
            speed, acceleration, jerk, steer = self.mpc_cycle()

        ack_msg = AckermannDriveStamped()
        ack_msg.header.stamp = self.get_clock().now().to_msg()
        ack_msg.header.frame_id = 'base_link'
        ack_msg.drive.steering_angle = float(steer)
        ack_msg.drive.speed = float(speed)
        ack_msg.drive.acceleration = float(acceleration)
        ack_msg.drive.jerk = float(jerk)
        self.drive_pub.publish(ack_msg)

    ############################################ MSG CREATION############################################
    # visualization utilities
    def visualize_steering(self, theta):

        quaternions = quaternion_from_euler(0, 0, theta)

        lookahead_marker = Marker()
        lookahead_marker.header.frame_id = "car_state/base_link"
        lookahead_marker.header.stamp = self.get_clock().now().to_msg()
        lookahead_marker.type = 0
        lookahead_marker.id = 50
        lookahead_marker.scale.x = 0.6
        lookahead_marker.scale.y = 0.05
        lookahead_marker.scale.z = 0.01
        lookahead_marker.color.r = 1.0
        lookahead_marker.color.g = 0.0
        lookahead_marker.color.b = 0.0
        lookahead_marker.color.a = 1.0
        lookahead_marker.pose.position.x = 0.0
        lookahead_marker.pose.position.y = 0.0
        lookahead_marker.pose.position.z = 0.0
        lookahead_marker.pose.orientation.x = quaternions[0]
        lookahead_marker.pose.orientation.y = quaternions[1]
        lookahead_marker.pose.orientation.z = quaternions[2]
        lookahead_marker.pose.orientation.w = quaternions[3]
        self.steering_pub.publish(lookahead_marker)

    def set_waypoint_markers(self, waypoints):
        wpnt_id = 0

        for waypoint in waypoints:
            waypoint_marker = self.markers_buf[wpnt_id]
            waypoint_marker.header.frame_id = "map"
            waypoint_marker.header.stamp = self.get_clock().now().to_msg()
            waypoint_marker.type = 2
            waypoint_marker.scale.x = 0.1
            waypoint_marker.scale.y = 0.1
            waypoint_marker.scale.z = 0.1
            waypoint_marker.color.r = 0.0
            waypoint_marker.color.g = 0.0
            waypoint_marker.color.b = 1.0
            waypoint_marker.color.a = 1.0
            waypoint_marker.pose.position.x = waypoint[0]
            waypoint_marker.pose.position.y = waypoint[1]
            waypoint_marker.pose.position.z = 0.0
            waypoint_marker.pose.orientation.x = 0.0
            waypoint_marker.pose.orientation.y = 0.0
            waypoint_marker.pose.orientation.z = 0.0
            waypoint_marker.pose.orientation.w = 1.0
            waypoint_marker.id = wpnt_id + 1
            wpnt_id += 1
        self.waypoint_array_buf.markers = self.markers_buf[:wpnt_id]
        self.waypoint_pub.publish(self.waypoint_array_buf)

    def set_lookahead_marker(self, lookahead_point, id):
        lookahead_marker = Marker()
        lookahead_marker.header.frame_id = "map"
        lookahead_marker.header.stamp = self.get_clock().now().to_msg()
        lookahead_marker.type = 2
        lookahead_marker.id = id
        lookahead_marker.scale.x = 0.15
        lookahead_marker.scale.y = 0.15
        lookahead_marker.scale.z = 0.15
        lookahead_marker.color.r = 1.0
        lookahead_marker.color.g = 0.0
        lookahead_marker.color.b = 0.0
        lookahead_marker.color.a = 1.0
        lookahead_marker.pose.position.x = lookahead_point[0]
        lookahead_marker.pose.position.y = lookahead_point[1]
        lookahead_marker.pose.position.z = 0.0
        lookahead_marker.pose.orientation.x = 0.0
        lookahead_marker.pose.orientation.y = 0.0
        lookahead_marker.pose.orientation.z = 0.0
        lookahead_marker.pose.orientation.w = 1.0
        self.lookahead_pub.publish(lookahead_marker)

    def visualize_trailing_opponent(self):
        if (self.state == "TRAILING" and (self.opponent is not None)):
            on = True
        else:
            on = False
        opponent_marker = Marker()
        opponent_marker.header.frame_id = "map"
        opponent_marker.header.stamp = self.get_clock().now().to_msg()
        opponent_marker.type = 2
        opponent_marker.scale.x = 0.3
        opponent_marker.scale.y = 0.3
        opponent_marker.scale.z = 0.3
        opponent_marker.color.r = 1.0
        opponent_marker.color.g = 0.0
        opponent_marker.color.b = 0.0
        opponent_marker.color.a = 1.0
        if self.opponent is not None:
            pos = self.converter.get_cartesian([self.opponent[0]], [self.opponent[1]])
            opponent_marker.pose.position.x = pos[0][0]
            opponent_marker.pose.position.y = pos[1][0]
            opponent_marker.pose.position.z = 0.0

        opponent_marker.pose.orientation.x = 0.0
        opponent_marker.pose.orientation.y = 0.0
        opponent_marker.pose.orientation.z = 0.0
        opponent_marker.pose.orientation.w = 1.0
        if not on:
            opponent_marker.action = Marker.DELETE
        self.trailing_pub.publish(opponent_marker)


def main():
    rclpy.init()
    node = Controller()
    try:
        rclpy.spin(node)
    finally:
        progress = getattr(node, 'progress_controller', None)
        if progress is not None:
            progress.shutdown()  # the critic learning's recording and learned critic
    rclpy.shutdown()
