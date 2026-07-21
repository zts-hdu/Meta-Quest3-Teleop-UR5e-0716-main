"""ROS 2 node serving WebXR and publishing MoveIt Servo twist commands."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional

from ament_index_python.packages import get_package_share_directory
from controller_manager_msgs.srv import ListControllers, SwitchController
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
import tf2_ros
from trajectory_msgs.msg import JointTrajectoryPoint

from .gripper import GripperConfig, SerialGripper, trigger_to_position
from .lerobot_recorder import CameraConfig, LeRobotRecorder, RecorderConfig
from .teleop_core import (
    PacketError,
    Quaternion,
    TeleopConfig,
    TeleopController,
    TwistCommand,
    Vector3,
    _apply_deadband,
    _clamp_norm,
    _normalize_quaternion,
    _quaternion_conjugate,
    _quaternion_multiply,
    _rotation_vector,
)
from .web_server import WebServer


class Quest3WebXRTeleop(Node):
    """Own the web server, safety state machine, and Servo publisher."""

    def __init__(self) -> None:
        """Initialize parameters, publisher, timer, and web server."""
        super().__init__("quest3_ur5e_teleop")
        self._declare_parameters()

        config = TeleopConfig(
            frame_id=str(self.get_parameter("frame_id").value),
            hand=str(self.get_parameter("hand").value),
            control_mode=str(self.get_parameter("control_mode").value),
            deadman_button=str(self.get_parameter("deadman_button").value),
            trigger_threshold=float(self.get_parameter("trigger_threshold").value),
            watchdog_timeout=float(self.get_parameter("watchdog_timeout").value),
            max_linear_speed=float(self.get_parameter("max_linear_speed").value),
            max_angular_speed=float(self.get_parameter("max_angular_speed").value),
            linear_scale=float(self.get_parameter("linear_scale").value),
            angular_scale=float(self.get_parameter("angular_scale").value),
            rotation_enabled=bool(self.get_parameter("rotation_enabled").value),
            base_yaw_offset=float(self.get_parameter("base_yaw_offset").value),
            use_client_timestamps=bool(
                self.get_parameter("use_client_timestamps").value
            ),
            smoothing=float(self.get_parameter("smoothing").value),
            linear_velocity_feedforward=float(
                self.get_parameter("linear_velocity_feedforward").value
            ),
            angular_velocity_feedforward=float(
                self.get_parameter("angular_velocity_feedforward").value
            ),
            linear_deadband=float(self.get_parameter("linear_deadband").value),
            angular_deadband=float(self.get_parameter("angular_deadband").value),
        )
        self._validate_config(config)
        self._controller = TeleopController(config)
        self._control_mode = config.control_mode
        self._tcp_frame = str(self.get_parameter("tcp_frame").value)
        self._tf_lookup_timeout = float(self.get_parameter("tf_lookup_timeout").value)
        self._pose_linear_gain = float(self.get_parameter("pose_linear_gain").value)
        self._pose_angular_gain = float(self.get_parameter("pose_angular_gain").value)
        self._pose_linear_smoothing = float(
            self.get_parameter("pose_linear_smoothing").value
        )
        self._pose_angular_smoothing = float(
            self.get_parameter("pose_angular_smoothing").value
        )
        self._pose_linear_feedforward = float(
            self.get_parameter("pose_linear_feedforward").value
        )
        self._pose_linear_feedforward_smoothing = float(
            self.get_parameter("pose_linear_feedforward_smoothing").value
        )
        self._pose_linear_error_limit = float(
            self.get_parameter("pose_linear_error_limit").value
        )
        self._pose_linear_settle_error = float(
            self.get_parameter("pose_linear_settle_error").value
        )
        self._pose_linear_settle_time = float(
            self.get_parameter("pose_linear_settle_time").value
        )
        self._pose_max_linear_accel = float(
            self.get_parameter("pose_max_linear_accel").value
        )
        self._pose_max_angular_accel = float(
            self.get_parameter("pose_max_angular_accel").value
        )
        self._pose_angular_feedforward = float(
            self.get_parameter("pose_angular_feedforward").value
        )
        self._pose_rotation_mapping = str(
            self.get_parameter("pose_rotation_mapping").value
        )
        if self._pose_rotation_mapping not in ("base_rotvec", "tcp_local_calibrated"):
            raise ValueError(
                "pose_rotation_mapping must be 'base_rotvec' "
                "or 'tcp_local_calibrated'"
            )
        self._incremental_position_scale = float(
            self.get_parameter("incremental_position_scale").value
        )
        self._incremental_rotation_scale = float(
            self.get_parameter("incremental_rotation_scale").value
        )
        self._hand_stationary_linear_epsilon = float(
            self.get_parameter("hand_stationary_linear_epsilon").value
        )
        self._hand_stationary_angular_epsilon = float(
            self.get_parameter("hand_stationary_angular_epsilon").value
        )
        self._hand_stationary_hold_time = float(
            self.get_parameter("hand_stationary_hold_time").value
        )
        self._target_anchor: Optional[Dict[str, Any]] = None
        self._rotation_calibration: Optional[Dict[str, Quaternion]] = None
        self._last_motion_web_position: Optional[Vector3] = None
        self._last_motion_web_orientation: Optional[Quaternion] = None
        self._stationary_since: Optional[float] = None
        self._filtered_linear_feedforward: Vector3 = (0.0, 0.0, 0.0)
        self._filtered_pose_linear: Vector3 = (0.0, 0.0, 0.0)
        self._filtered_pose_angular: Vector3 = (0.0, 0.0, 0.0)
        self._slewed_pose_linear: Vector3 = (0.0, 0.0, 0.0)
        self._slewed_pose_angular: Vector3 = (0.0, 0.0, 0.0)
        self._gripper = SerialGripper(self._gripper_config(), self.get_logger())
        self._recorder = self._recorder_config()
        self._joint_names = [
            str(name)
            for name in self.get_parameter("robot_joint_names").value
        ]
        self._latest_joint_positions: Optional[list[float]] = None
        self._latest_joint_velocities: Optional[list[float]] = None
        self._latest_joint_state_at = 0.0
        self._ready_state_file = Path(
            str(self.get_parameter("ready_state_file").value)
        ).expanduser()
        self._ready_motion_duration = float(
            self.get_parameter("ready_motion_duration").value
        )
        self._ready_start_delay = float(self.get_parameter("ready_start_delay").value)
        self._ready_goal_time_tolerance = float(
            self.get_parameter("ready_goal_time_tolerance").value
        )
        self._ready_action = str(self.get_parameter("ready_trajectory_action").value)
        self._ready_client = ActionClient(
            self, FollowJointTrajectory, self._ready_action
        )
        self._ready_switch_controllers = bool(
            self.get_parameter("ready_switch_controllers").value
        )
        self._ready_restore_controllers = bool(
            self.get_parameter("ready_restore_controllers").value
        )
        self._ready_activate_controllers = [
            str(name)
            for name in self.get_parameter("ready_activate_controllers").value
        ]
        self._ready_deactivate_controllers = [
            str(name)
            for name in self.get_parameter("ready_deactivate_controllers").value
        ]
        self._controller_manager_switch_service = str(
            self.get_parameter("controller_manager_switch_service").value
        )
        self._controller_switch_client = self.create_client(
            SwitchController, self._controller_manager_switch_service
        )
        controller_manager_base = self._controller_manager_switch_service.rsplit("/", 1)[0]
        self._controller_list_client = self.create_client(
            ListControllers, f"{controller_manager_base}/list_controllers"
        )
        self._last_gripper_pressed = False
        self._gripper.start()
        self._lock = threading.Lock()
        self._owner: Optional[str] = None
        self._last_reason = ""
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        topic = str(self.get_parameter("command_topic").value)
        self._publisher = self.create_publisher(TwistStamped, topic, 10)
        self._joint_state_sub = self.create_subscription(
            JointState,
            str(self.get_parameter("joint_state_topic").value),
            self._on_joint_state,
            20,
        )
        publish_rate = float(self.get_parameter("publish_rate").value)
        self._timer = self.create_timer(1.0 / publish_rate, self._publish)

        share = Path(get_package_share_directory("quest3_ur5e_teleop"))
        self._server = WebServer(
            host=str(self.get_parameter("server_host").value),
            port=int(self.get_parameter("server_port").value),
            web_root=share / "web",
            packet_callback=self._on_packet,
            disconnect_callback=self._on_disconnect,
            recorder=self._recorder,
            ready_callback=self._move_to_ready,
            load_ready_callback=self._load_ready_from_current_state,
            certfile=str(self.get_parameter("certfile").value),
            keyfile=str(self.get_parameter("keyfile").value),
        )
        self._server.start()
        scheme = "https" if self._server.secure else "http"
        port = int(self.get_parameter("server_port").value)
        self.get_logger().info(f"Quest 3 page ready at {scheme}://<PC-IP>:{port}/")
        if not self._server.secure:
            self.get_logger().warning(
                "HTTP mode is for desktop tests only; " "Quest WebXR requires HTTPS."
            )
        self.get_logger().info(
            f"Publishing {topic} in frame {config.frame_id}; "
            f"deadman={config.hand}.{config.deadman_button}>{config.trigger_threshold:.2f}, "
            f"mode={config.control_mode}, rotation={config.rotation_enabled}, "
            f"base_yaw={config.base_yaw_offset:.3f}rad, "
            f"watchdog={config.watchdog_timeout:.3f}s"
        )

    def _declare_parameters(self) -> None:
        self.declare_parameter("server_host", "0.0.0.0")
        self.declare_parameter("server_port", 8443)
        self.declare_parameter("certfile", "")
        self.declare_parameter("keyfile", "")
        self.declare_parameter("command_topic", "/servo_node/delta_twist_cmds")
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("tcp_frame", "tool0")
        self.declare_parameter("hand", "right")
        self.declare_parameter("control_mode", "incremental_pose")
        self.declare_parameter("deadman_button", "squeeze")
        self.declare_parameter("publish_rate", 50.0)
        self.declare_parameter("watchdog_timeout", 0.2)
        self.declare_parameter("trigger_threshold", 0.5)
        self.declare_parameter("max_linear_speed", 16.0)
        self.declare_parameter("max_angular_speed", 20.0)
        self.declare_parameter("linear_scale", 3.0)
        self.declare_parameter("angular_scale", 2.5)
        self.declare_parameter("rotation_enabled", True)
        self.declare_parameter("base_yaw_offset", 0.0)
        self.declare_parameter("use_client_timestamps", True)
        self.declare_parameter("smoothing", 0.9)
        self.declare_parameter("linear_velocity_feedforward", 0.0)
        self.declare_parameter("angular_velocity_feedforward", 0.0)
        self.declare_parameter("linear_deadband", 0.015)
        self.declare_parameter("angular_deadband", 0.03)
        self.declare_parameter("pose_linear_gain", 18.0)
        self.declare_parameter("pose_angular_gain", 26.0)
        self.declare_parameter("pose_linear_smoothing", 0.08)
        self.declare_parameter("pose_angular_smoothing", 0.08)
        self.declare_parameter("pose_linear_feedforward", 2.4)
        self.declare_parameter("pose_linear_feedforward_smoothing", 0.35)
        self.declare_parameter("pose_linear_error_limit", 0.0)
        self.declare_parameter("pose_linear_settle_error", 0.002)
        self.declare_parameter("pose_linear_settle_time", 0.12)
        self.declare_parameter("pose_max_linear_accel", 3.0)
        self.declare_parameter("pose_max_angular_accel", 8.0)
        self.declare_parameter("pose_angular_feedforward", 2.8)
        self.declare_parameter("pose_rotation_mapping", "base_rotvec")
        self.declare_parameter("incremental_position_scale", 1.0)
        self.declare_parameter("incremental_rotation_scale", 1.0)
        self.declare_parameter("hand_stationary_linear_epsilon", 0.00035)
        self.declare_parameter("hand_stationary_angular_epsilon", 0.001)
        self.declare_parameter("hand_stationary_hold_time", 0.04)
        self.declare_parameter("tf_lookup_timeout", 0.03)
        self.declare_parameter("gripper_enabled", False)
        self.declare_parameter("gripper_protocol", "robotiq_2f")
        self.declare_parameter("gripper_port", "/dev/ttyUSB0")
        self.declare_parameter("gripper_baudrate", 115200)
        self.declare_parameter("gripper_slave_id", 9)
        self.declare_parameter("gripper_trigger_threshold", 0.5)
        self.declare_parameter("gripper_mode", "toggle")
        self.declare_parameter("gripper_open_position", 0)
        self.declare_parameter("gripper_close_position", 255)
        self.declare_parameter("gripper_position_min_delta", 3)
        self.declare_parameter("gripper_speed", 128)
        self.declare_parameter("gripper_force", 80)
        self.declare_parameter("gripper_min_interval", 0.15)
        self.declare_parameter("gripper_activate_on_start", True)
        self.declare_parameter("gripper_open_on_start", False)
        self.declare_parameter("gripper_serial_open_command", "")
        self.declare_parameter("gripper_serial_close_command", "")
        self.declare_parameter("lerobot_enabled", True)
        self.declare_parameter("lerobot_root", "/home/robot/quest_ur5e_ws/lerobot_datasets")
        self.declare_parameter("lerobot_repo_id", "local/quest3_ur5e")
        self.declare_parameter("lerobot_fps", 30.0)
        self.declare_parameter("lerobot_robot_type", "ur5e_quest3_webxr")
        self.declare_parameter("lerobot_require_official", True)
        self.declare_parameter("joint_state_topic", "/joint_states")
        self.declare_parameter(
            "ready_state_file",
            "/home/robot/.quest3_ur5e_teleop/ready_joint_state.json",
        )
        self.declare_parameter(
            "ready_trajectory_action",
            "/scaled_joint_trajectory_controller/follow_joint_trajectory",
        )
        self.declare_parameter("ready_motion_duration", 3.0)
        self.declare_parameter("ready_start_delay", 0.2)
        self.declare_parameter("ready_goal_time_tolerance", 1.0)
        self.declare_parameter("ready_switch_controllers", True)
        self.declare_parameter("ready_restore_controllers", True)
        self.declare_parameter(
            "ready_activate_controllers", ["scaled_joint_trajectory_controller"]
        )
        self.declare_parameter(
            "ready_deactivate_controllers", ["forward_position_controller"]
        )
        self.declare_parameter(
            "controller_manager_switch_service", "/controller_manager/switch_controller"
        )
        self.declare_parameter(
            "robot_joint_names",
            [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
        )
        self.declare_parameter("camera_device", "auto")
        self.declare_parameter("camera_width", 640)
        self.declare_parameter("camera_height", 480)
        self.declare_parameter("camera_fps", 30.0)
        self.declare_parameter("camera_jpeg_quality", 82)

    def _gripper_config(self) -> GripperConfig:
        return GripperConfig(
            enabled=bool(self.get_parameter("gripper_enabled").value),
            protocol=str(self.get_parameter("gripper_protocol").value),
            port=str(self.get_parameter("gripper_port").value),
            baudrate=int(self.get_parameter("gripper_baudrate").value),
            slave_id=int(self.get_parameter("gripper_slave_id").value),
            trigger_threshold=float(
                self.get_parameter("gripper_trigger_threshold").value
            ),
            mode=str(self.get_parameter("gripper_mode").value),
            open_position=int(self.get_parameter("gripper_open_position").value),
            close_position=int(self.get_parameter("gripper_close_position").value),
            position_min_delta=int(
                self.get_parameter("gripper_position_min_delta").value
            ),
            speed=int(self.get_parameter("gripper_speed").value),
            force=int(self.get_parameter("gripper_force").value),
            min_interval=float(self.get_parameter("gripper_min_interval").value),
            activate_on_start=bool(
                self.get_parameter("gripper_activate_on_start").value
            ),
            open_on_start=bool(self.get_parameter("gripper_open_on_start").value),
            serial_open_command=str(
                self.get_parameter("gripper_serial_open_command").value
            ),
            serial_close_command=str(
                self.get_parameter("gripper_serial_close_command").value
            ),
        )

    def _recorder_config(self) -> Optional[LeRobotRecorder]:
        if not bool(self.get_parameter("lerobot_enabled").value):
            return None
        recorder_config = RecorderConfig(
            root=str(self.get_parameter("lerobot_root").value),
            repo_id=str(self.get_parameter("lerobot_repo_id").value),
            fps=float(self.get_parameter("lerobot_fps").value),
            robot_type=str(self.get_parameter("lerobot_robot_type").value),
            require_official_lerobot=bool(
                self.get_parameter("lerobot_require_official").value
            ),
        )
        camera_config = CameraConfig(
            device=str(self.get_parameter("camera_device").value),
            width=int(self.get_parameter("camera_width").value),
            height=int(self.get_parameter("camera_height").value),
            fps=float(self.get_parameter("camera_fps").value),
            jpeg_quality=int(self.get_parameter("camera_jpeg_quality").value),
        )
        return LeRobotRecorder(recorder_config, camera_config, self.get_logger())

    @staticmethod
    def _validate_config(config: TeleopConfig) -> None:
        if config.hand not in ("left", "right"):
            raise ValueError("hand must be 'left' or 'right'")
        if config.control_mode not in ("incremental_pose", "pose_delta", "velocity"):
            raise ValueError(
                "control_mode must be 'incremental_pose', 'pose_delta' or 'velocity'"
            )
        if config.deadman_button not in ("trigger", "squeeze"):
            raise ValueError("deadman_button must be 'trigger' or 'squeeze'")
        if config.watchdog_timeout <= 0.0:
            raise ValueError("watchdog_timeout must be positive")
        if config.max_linear_speed <= 0.0:
            raise ValueError("max_linear_speed must be positive")
        if config.max_angular_speed <= 0.0:
            raise ValueError("max_angular_speed must be positive")
        if config.linear_velocity_feedforward < 0.0:
            raise ValueError("linear_velocity_feedforward must be non-negative")
        if config.angular_velocity_feedforward < 0.0:
            raise ValueError("angular_velocity_feedforward must be non-negative")

    def _on_packet(self, client_id: str, packet: Any) -> Dict[str, Any]:
        packet_type = packet.get("type") if isinstance(packet, dict) else None
        with self._lock:
            # Any connected client may always stop the robot.
            if packet_type == "estop":
                command = self._controller.process(packet, time.monotonic())
            else:
                if self._owner is None:
                    self._owner = client_id
                    self.get_logger().info(f"Control acquired by client {client_id[:8]}")
                if self._owner != client_id:
                    return {
                        "type": "error",
                        "code": "busy",
                        "message": ("another browser owns teleoperation control"),
                    }
                try:
                    command = self._controller.process(packet, time.monotonic())
                    if (
                        self._control_mode == "incremental_pose"
                        and isinstance(packet, dict)
                        and packet.get("type") == "controller_state"
                    ):
                        command = self._incremental_pose_command(packet, command)
                        self._controller.override_command(command)
                    self._update_gripper(packet)
                    if (
                        self._recorder is not None
                        and isinstance(packet, dict)
                        and packet.get("type") == "controller_state"
                    ):
                        self._recorder.record_sample(
                            packet,
                            command,
                            bool(self._gripper.closed),
                            self._gripper.position,
                        )
                except PacketError as error:
                    self._controller.stop("invalid_packet")
                    self.get_logger().warning(f"Rejected packet: {error}")
                    return {
                        "type": "error",
                        "code": "invalid_packet",
                        "message": str(error),
                    }
        return {
            "type": "ack",
            "seq": self._controller.last_sequence,
            "enabled": command.enabled,
            "reason": command.reason,
            "estop": self._controller.estop_latched,
            "gripper_closed": self._gripper.closed,
            "gripper_position": self._gripper.position,
            "base_yaw_offset": self._controller.base_yaw_offset,
            "base_calibration": self._controller.base_calibration,
        }

    def _update_gripper(self, packet: Any) -> None:
        if not self._gripper.enabled:
            return
        if not isinstance(packet, dict) or packet.get("type") != "controller_state":
            return
        if packet.get("handedness") != self._controller.config.hand:
            return
        if packet.get("tracking") is not True or packet.get("enable") is not True:
            return
        if self._controller.estop_latched:
            return
        buttons = packet.get("buttons")
        if not isinstance(buttons, dict):
            return
        try:
            trigger = float(buttons.get("trigger", 0.0))
        except (TypeError, ValueError):
            return
        pressed = trigger > self._gripper.config.trigger_threshold
        mode = self._gripper.config.mode
        try:
            if mode == "hold":
                self._gripper.set_closed(pressed)
            elif mode == "toggle":
                if pressed and not self._last_gripper_pressed:
                    self._gripper.set_closed(not bool(self._gripper.closed), force=True)
            elif mode == "proportional":
                self._gripper.set_position(
                    trigger_to_position(
                        trigger,
                        self._gripper.config.trigger_threshold,
                        self._gripper.config.open_position,
                        self._gripper.config.close_position,
                    )
                )
            else:
                self.get_logger().warning(f"Unsupported gripper mode: {mode}")
        except Exception as error:
            self.get_logger().error(f"Gripper command failed: {error}")
        finally:
            self._last_gripper_pressed = pressed

    def _incremental_pose_command(
        self, packet: Dict[str, Any], safety_command: TwistCommand
    ) -> TwistCommand:
        if not safety_command.enabled:
            self._reset_incremental_pose_tracking()
            if safety_command.reason in ("anchored", "reanchored"):
                try:
                    web_position, web_orientation = _packet_pose(packet)
                    tcp_position, tcp_orientation = self._current_tcp_pose()
                except Exception as error:
                    self.get_logger().warning(
                        f"Incremental pose anchor skipped: {error}"
                    )
                    return TwistCommand(reason="tcp_pose_unavailable")
                self._set_incremental_anchor(
                    web_position, web_orientation, tcp_position, tcp_orientation
                )
            return safety_command

        if self._target_anchor is None:
            try:
                web_position, web_orientation = _packet_pose(packet)
                tcp_position, tcp_orientation = self._current_tcp_pose()
            except Exception as error:
                self.get_logger().warning(f"Incremental pose init failed: {error}")
                return TwistCommand(reason="tcp_pose_unavailable")
            self._set_incremental_anchor(
                web_position, web_orientation, tcp_position, tcp_orientation
            )
            return TwistCommand(reason="anchored")

        try:
            web_position, web_orientation = _packet_pose(packet)
            current_position, current_orientation = self._current_tcp_pose()
        except Exception as error:
            self.get_logger().warning(f"Incremental pose feedback failed: {error}")
            return TwistCommand(reason="tcp_pose_unavailable")

        gain = float(packet.get("gain", 1.0))
        now = time.monotonic()
        previous_web_position: Vector3 = self._target_anchor["web_position"]
        previous_web_orientation: Quaternion = self._target_anchor["web_orientation"]
        previous_web_time = float(self._target_anchor.get("web_time", now))
        position_anchor_web: Vector3 = self._target_anchor[
            "position_anchor_web_position"
        ]
        position_anchor_tcp: Vector3 = self._target_anchor[
            "position_anchor_tcp_position"
        ]

        web_position_delta = tuple(
            (current - previous) * self._incremental_position_scale
            for current, previous in zip(web_position, previous_web_position)
        )
        base_position_delta = self._webxr_vector_to_base(web_position_delta)  # type: ignore[arg-type]
        frame_dt = max(1e-3, now - previous_web_time)
        session_web_position_delta = tuple(
            (current - anchor) * self._incremental_position_scale
            for current, anchor in zip(web_position, position_anchor_web)
        )
        session_base_position_delta = self._webxr_vector_to_base(
            session_web_position_delta  # type: ignore[arg-type]
        )
        desired_position = tuple(
            anchor + delta
            for anchor, delta in zip(position_anchor_tcp, session_base_position_delta)
        )
        target_position = self._limit_linear_target(desired_position, current_position)
        hand_stationary = self._hand_is_stationary(web_position, web_orientation, now)

        rotation_anchor_web_orientation: Quaternion = self._target_anchor[
            "rotation_anchor_web_orientation"
        ]
        rotation_anchor_tcp_orientation: Quaternion = self._target_anchor[
            "rotation_anchor_tcp_orientation"
        ]
        if self._pose_rotation_mapping == "tcp_local_calibrated":
            hand_session_delta = _quaternion_delta_local(
                rotation_anchor_web_orientation, web_orientation
            )
            if self._incremental_rotation_scale != 1.0:
                hand_session_delta = _scale_quaternion_delta(
                    hand_session_delta, self._incremental_rotation_scale
                )
            if self._rotation_calibration is not None:
                hand_session_delta = _change_quaternion_basis(
                    hand_session_delta, self._rotation_calibration["hand_to_tcp"]
                )
            target_orientation = _normalize_quaternion(
                _quaternion_multiply(rotation_anchor_tcp_orientation, hand_session_delta)
            )
        else:
            session_rotvec_web = tuple(
                component * self._incremental_rotation_scale
                for component in _rotation_vector(
                    rotation_anchor_web_orientation, web_orientation
                )
            )
            session_rotvec_base = self._webxr_vector_to_base(session_rotvec_web)
            target_orientation = _normalize_quaternion(
                _quaternion_multiply(
                    _quaternion_from_rotvec(session_rotvec_base),
                    rotation_anchor_tcp_orientation,
                )
            )
        self._target_anchor["web_position"] = web_position
        self._target_anchor["web_orientation"] = web_orientation
        self._target_anchor["web_time"] = now
        self._target_anchor["target_position"] = target_position
        self._target_anchor["desired_position"] = desired_position
        self._target_anchor["target_orientation"] = target_orientation
        self._last_motion_web_position = web_position
        self._last_motion_web_orientation = web_orientation

        linear_error = tuple(
            target - current
            for target, current in zip(target_position, current_position)
        )
        angular_error = _rotation_vector(current_orientation, target_orientation)
        if hand_stationary and not self._should_settle_linear_target(linear_error, now):
            self._snap_incremental_target(
                web_position, web_orientation, current_position, current_orientation
            )
            self._filtered_linear_feedforward = (0.0, 0.0, 0.0)
            self._filtered_pose_linear = (0.0, 0.0, 0.0)
            self._filtered_pose_angular = (0.0, 0.0, 0.0)
            self._slewed_pose_linear = (0.0, 0.0, 0.0)
            self._slewed_pose_angular = (0.0, 0.0, 0.0)
            return TwistCommand(reason="hand_stationary")
        linear_feedback = tuple(
            self._pose_linear_gain * gain * value for value in linear_error
        )
        linear_feedforward = (
            (0.0, 0.0, 0.0)
            if hand_stationary
            else self._linear_feedforward(base_position_delta, frame_dt, gain)
        )
        linear_feedforward = self._smooth_linear_feedforward(linear_feedforward)
        linear = tuple(
            feedback + feedforward
            for feedback, feedforward in zip(linear_feedback, linear_feedforward)
        )  # type: ignore[assignment]
        angular_gain = self._pose_angular_gain * max(
            0.0, self._controller.config.angular_scale
        )
        angular_feedback = tuple(
            angular_gain * gain * value for value in angular_error
        )
        angular_feedforward = self._rotation_feedforward(
            previous_web_orientation,
            web_orientation,
            frame_dt,
            gain,
        )
        angular = tuple(
            feedback + feedforward
            for feedback, feedforward in zip(angular_feedback, angular_feedforward)
        )  # type: ignore[assignment]
        linear = _apply_deadband(linear, self._controller.config.linear_deadband)
        angular = _apply_deadband(angular, self._controller.config.angular_deadband)
        if not self._controller.config.rotation_enabled:
            angular = (0.0, 0.0, 0.0)
        linear = _clamp_norm(linear, self._controller.config.max_linear_speed)
        angular = _clamp_norm(angular, self._controller.config.max_angular_speed)
        linear, angular = self._smooth_incremental_pose(linear, angular)
        linear, angular = self._limit_pose_command_slew(linear, angular, frame_dt)
        return TwistCommand(linear, angular, True, "incremental_pose")

    def _smooth_incremental_pose(
        self, linear: Vector3, angular: Vector3
    ) -> tuple[Vector3, Vector3]:
        alpha = max(0.0, min(1.0, self._controller.config.smoothing))
        linear_alpha = self._smoothing_alpha(self._pose_linear_smoothing, alpha)
        angular_alpha = self._smoothing_alpha(self._pose_angular_smoothing, alpha)
        self._filtered_pose_linear = tuple(
            linear_alpha * previous + (1.0 - linear_alpha) * current
            for previous, current in zip(self._filtered_pose_linear, linear)
        )  # type: ignore[assignment]
        self._filtered_pose_angular = tuple(
            angular_alpha * previous + (1.0 - angular_alpha) * current
            for previous, current in zip(self._filtered_pose_angular, angular)
        )  # type: ignore[assignment]
        return self._filtered_pose_linear, self._filtered_pose_angular

    def _limit_pose_command_slew(
        self, linear: Vector3, angular: Vector3, dt: float
    ) -> tuple[Vector3, Vector3]:
        dt = max(1e-3, min(0.05, dt))
        linear = self._limit_vector_step(
            self._slewed_pose_linear,
            linear,
            self._pose_max_linear_accel * dt,
        )
        angular = self._limit_vector_step(
            self._slewed_pose_angular,
            angular,
            self._pose_max_angular_accel * dt,
        )
        self._slewed_pose_linear = linear
        self._slewed_pose_angular = angular
        return linear, angular

    @staticmethod
    def _limit_vector_step(
        previous: Vector3, target: Vector3, max_step: float
    ) -> Vector3:
        if max_step <= 0.0:
            return target
        delta = tuple(
            current - prior for current, prior in zip(target, previous)
        )
        limited_delta = _clamp_norm(delta, max_step)
        return tuple(
            prior + change for prior, change in zip(previous, limited_delta)
        )  # type: ignore[return-value]

    @staticmethod
    def _smoothing_alpha(value: float, fallback: float) -> float:
        if value < 0.0:
            value = fallback
        return max(0.0, min(1.0, value))

    def _linear_feedforward(
        self, base_position_delta: Vector3, dt: float, gain: float
    ) -> Vector3:
        if self._pose_linear_feedforward <= 0.0 or dt > 0.2:
            return (0.0, 0.0, 0.0)
        scale = self._pose_linear_feedforward * gain / dt
        return tuple(component * scale for component in base_position_delta)  # type: ignore[return-value]

    def _smooth_linear_feedforward(self, linear: Vector3) -> Vector3:
        alpha = self._smoothing_alpha(self._pose_linear_feedforward_smoothing, 0.0)
        self._filtered_linear_feedforward = tuple(
            alpha * previous + (1.0 - alpha) * current
            for previous, current in zip(self._filtered_linear_feedforward, linear)
        )  # type: ignore[assignment]
        return self._filtered_linear_feedforward

    def _limit_linear_target(
        self, target_position: Vector3, current_position: Vector3
    ) -> Vector3:
        if self._pose_linear_error_limit <= 0.0:
            return target_position
        error = tuple(
            target - current
            for target, current in zip(target_position, current_position)
        )
        limited_error = _clamp_norm(error, self._pose_linear_error_limit)
        return tuple(
            current + limited
            for current, limited in zip(current_position, limited_error)
        )  # type: ignore[return-value]

    def _should_settle_linear_target(self, linear_error: Vector3, now: float) -> bool:
        if self._pose_linear_settle_time <= 0.0:
            return False
        error_norm = math.sqrt(sum(component * component for component in linear_error))
        if error_norm <= self._pose_linear_settle_error:
            return False
        if self._stationary_since is None:
            return False
        return now - self._stationary_since <= self._pose_linear_settle_time

    def _rotation_feedforward(
        self,
        previous_web_orientation: Quaternion,
        web_orientation: Quaternion,
        dt: float,
        gain: float,
    ) -> Vector3:
        if self._pose_angular_feedforward <= 0.0 or dt > 0.2:
            return (0.0, 0.0, 0.0)
        frame_rotvec_web = _rotation_vector(previous_web_orientation, web_orientation)
        frame_rotvec_base = self._webxr_vector_to_base(frame_rotvec_web)
        scale = (
            self._pose_angular_feedforward
            * self._incremental_rotation_scale
            * max(0.0, self._controller.config.angular_scale)
            * gain
            / dt
        )
        return tuple(component * scale for component in frame_rotvec_base)  # type: ignore[return-value]

    def _webxr_vector_to_base(self, vector: Vector3) -> Vector3:
        return self._controller._webxr_to_base(vector)

    def _set_incremental_anchor(
        self,
        web_position: Vector3,
        web_orientation: Quaternion,
        tcp_position: Vector3,
        tcp_orientation: Quaternion,
        use_rotation_calibration: bool = True,
    ) -> None:
        anchor_web_orientation = web_orientation
        anchor_tcp_orientation = tcp_orientation
        self._target_anchor = {
            "web_position": web_position,
            "web_orientation": anchor_web_orientation,
            "web_time": time.monotonic(),
            "position_anchor_web_position": web_position,
            "position_anchor_tcp_position": tcp_position,
            "desired_position": tcp_position,
            "target_position": tcp_position,
            "target_orientation": anchor_tcp_orientation,
            "rotation_anchor_web_orientation": anchor_web_orientation,
            "rotation_anchor_tcp_orientation": anchor_tcp_orientation,
        }
        self._last_motion_web_position = web_position
        self._last_motion_web_orientation = web_orientation
        self._stationary_since = None

    def _snap_incremental_target(
        self,
        web_position: Vector3,
        web_orientation: Quaternion,
        tcp_position: Vector3,
        tcp_orientation: Quaternion,
    ) -> None:
        if self._target_anchor is None:
            return
        self._target_anchor["web_position"] = web_position
        self._target_anchor["web_orientation"] = web_orientation
        self._target_anchor["web_time"] = time.monotonic()
        self._target_anchor["position_anchor_web_position"] = web_position
        self._target_anchor["position_anchor_tcp_position"] = tcp_position
        self._target_anchor["desired_position"] = tcp_position
        self._target_anchor["target_position"] = tcp_position
        self._target_anchor["target_orientation"] = tcp_orientation
        self._target_anchor["rotation_anchor_web_orientation"] = web_orientation
        self._target_anchor["rotation_anchor_tcp_orientation"] = tcp_orientation
        self._last_motion_web_position = web_position
        self._last_motion_web_orientation = web_orientation
        self._filtered_linear_feedforward = (0.0, 0.0, 0.0)
        self._slewed_pose_linear = (0.0, 0.0, 0.0)
        self._slewed_pose_angular = (0.0, 0.0, 0.0)

    def _reset_incremental_pose_tracking(self) -> None:
        self._target_anchor = None
        self._last_motion_web_position = None
        self._last_motion_web_orientation = None
        self._stationary_since = None
        self._filtered_linear_feedforward = (0.0, 0.0, 0.0)
        self._filtered_pose_linear = (0.0, 0.0, 0.0)
        self._filtered_pose_angular = (0.0, 0.0, 0.0)
        self._slewed_pose_linear = (0.0, 0.0, 0.0)
        self._slewed_pose_angular = (0.0, 0.0, 0.0)

    def _hand_is_stationary(
        self, web_position: Vector3, web_orientation: Quaternion, now: float
    ) -> bool:
        if (
            self._last_motion_web_position is None
            or self._last_motion_web_orientation is None
        ):
            return False
        linear_delta = math.sqrt(
            sum(
                (current - previous) * (current - previous)
                for current, previous in zip(web_position, self._last_motion_web_position)
            )
        )
        angular_delta = math.sqrt(
            sum(
                component * component
                for component in _rotation_vector(
                    self._last_motion_web_orientation, web_orientation
                )
            )
        )
        below_threshold = (
            linear_delta <= self._hand_stationary_linear_epsilon
            and angular_delta <= self._hand_stationary_angular_epsilon
        )
        if not below_threshold:
            self._stationary_since = None
            return False
        if self._hand_stationary_hold_time <= 0.0:
            return True
        if self._stationary_since is None:
            self._stationary_since = now
            return False
        return now - self._stationary_since >= self._hand_stationary_hold_time

    def _current_tcp_pose(self) -> tuple[Vector3, Quaternion]:
        transform = self._tf_buffer.lookup_transform(
            self._controller.config.frame_id,
            self._tcp_frame,
            Time(),
            timeout=Duration(seconds=self._tf_lookup_timeout),
        )
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        return (
            (translation.x, translation.y, translation.z),
            _normalize_quaternion((rotation.x, rotation.y, rotation.z, rotation.w)),
        )

    def _switch_ready_controllers(self, enable_ready: bool) -> None:
        activate = (
            self._ready_activate_controllers
            if enable_ready
            else self._ready_deactivate_controllers
        )
        deactivate = (
            self._ready_deactivate_controllers
            if enable_ready
            else self._ready_activate_controllers
        )
        states = self._controller_states()
        if states:
            activate = [name for name in activate if states.get(name) != "active"]
            deactivate = [name for name in deactivate if states.get(name) == "active"]
        if not activate and not deactivate:
            action = "ready" if enable_ready else "servo"
            self.get_logger().info(f"Ready controller switch skipped; already in {action} state")
            return
        if not self._controller_switch_client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError(
                f"controller switch service unavailable: "
                f"{self._controller_manager_switch_service}"
            )
        request = SwitchController.Request()
        if hasattr(request, "activate_controllers"):
            request.activate_controllers = list(activate)
            request.deactivate_controllers = list(deactivate)
            request.activate_asap = True
        else:
            request.start_controllers = list(activate)
            request.stop_controllers = list(deactivate)
            request.start_asap = True
        # Ready moves intentionally swap between Servo's forward position controller
        # and the trajectory controller. Use BEST_EFFORT so repeated A presses or a
        # partially-restored controller state do not fail just because one requested
        # controller is already active/inactive.
        request.strictness = SwitchController.Request.BEST_EFFORT
        _set_duration(request.timeout, 5.0)
        future = self._controller_switch_client.call_async(request)
        if not _wait_future(future, 6.0):
            raise RuntimeError("controller switch timed out")
        result = future.result()
        if result is None or not bool(result.ok):
            action = "activate ready" if enable_ready else "restore servo"
            raise RuntimeError(f"controller switch failed while trying to {action}")
        self.get_logger().info(
            "Ready controller switch: "
            f"activate={activate or '[]'}, deactivate={deactivate or '[]'}"
        )

    def _controller_states(self) -> Dict[str, str]:
        if not self._controller_list_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warning("controller list service unavailable; switching without filtering")
            return {}
        future = self._controller_list_client.call_async(ListControllers.Request())
        if not _wait_future(future, 2.0):
            self.get_logger().warning("controller list timed out; switching without filtering")
            return {}
        result = future.result()
        if result is None:
            self.get_logger().warning("controller list failed; switching without filtering")
            return {}
        return {
            str(controller.name): str(controller.state)
            for controller in result.controller
        }

    def _on_disconnect(self, client_id: str) -> None:
        with self._lock:
            if self._owner == client_id:
                self._controller.stop("disconnected")
                self._reset_incremental_pose_tracking()
                self._owner = None
                self.get_logger().warning(f"Control client {client_id[:8]} disconnected; stopped")

    def _on_joint_state(self, message: JointState) -> None:
        index_by_name = {name: index for index, name in enumerate(message.name)}
        positions = []
        velocities = []
        for name in self._joint_names:
            index = index_by_name.get(name)
            if index is None:
                self.get_logger().warning(
                    f"JointState missing configured UR5e joint '{name}'"
                )
                return
            positions.append(_sequence_value(message.position, index))
            velocities.append(_sequence_value(message.velocity, index))
        with self._lock:
            self._latest_joint_positions = positions
            self._latest_joint_velocities = velocities
            self._latest_joint_state_at = time.monotonic()
        if self._recorder is None:
            return
        gripper_position = self._gripper.position
        gripper = 1.0 if bool(self._gripper.closed) else 0.0
        if gripper_position is not None:
            gripper = max(0.0, min(1.0, float(gripper_position) / 255.0))
        self._recorder.update_robot_state([*positions, *velocities, gripper])

    def _load_ready_from_current_state(self, _payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            positions = (
                list(self._latest_joint_positions)
                if self._latest_joint_positions is not None
                else None
            )
            velocities = (
                list(self._latest_joint_velocities)
                if self._latest_joint_velocities is not None
                else [0.0] * len(self._joint_names)
            )
            age = time.monotonic() - self._latest_joint_state_at
        if positions is None or age > 1.0:
            raise RuntimeError("no fresh /joint_states available for ready pose")
        state = {
            "joint_names": list(self._joint_names),
            "positions": positions,
            "velocities": velocities,
            "saved_at": time.time(),
            "source": "quest3_ur5e_teleop",
        }
        self._ready_state_file.parent.mkdir(parents=True, exist_ok=True)
        self._ready_state_file.write_text(
            json.dumps(state, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.get_logger().info(f"Ready joint state saved to {self._ready_state_file}")
        return {
            "ready_path": str(self._ready_state_file),
            "joint_names": list(self._joint_names),
            "positions": positions,
        }

    def _move_to_ready(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self._ready_state_file.exists():
            raise RuntimeError(
                f"ready state not loaded; click 装载 first ({self._ready_state_file})"
            )
        state = json.loads(self._ready_state_file.read_text(encoding="utf-8"))
        joint_names = [str(name) for name in state.get("joint_names", [])]
        positions = [float(value) for value in state.get("positions", [])]
        if joint_names != self._joint_names:
            raise RuntimeError(
                "ready joint names do not match current robot_joint_names"
            )
        if len(positions) != len(self._joint_names):
            raise RuntimeError("ready state position length is invalid")
        with self._lock:
            self._controller.stop("move_to_ready")
            current_positions = (
                list(self._latest_joint_positions)
                if self._latest_joint_positions is not None
                else None
            )
            current_velocities = (
                list(self._latest_joint_velocities)
                if self._latest_joint_velocities is not None
                else [0.0] * len(self._joint_names)
            )
            joint_state_age = time.monotonic() - self._latest_joint_state_at
        attempted_ready_switch = False
        try:
            if self._ready_switch_controllers:
                attempted_ready_switch = True
                self._switch_ready_controllers(enable_ready=True)
            if not self._ready_client.wait_for_server(timeout_sec=1.0):
                raise RuntimeError(
                    f"trajectory action unavailable: {self._ready_action}"
                )
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = list(self._joint_names)
            points: list[JointTrajectoryPoint] = []
            duration = max(0.5, self._ready_motion_duration)
            start_delay = max(0.05, self._ready_start_delay)
            if (
                current_positions is not None
                and len(current_positions) == len(self._joint_names)
                and joint_state_age <= 1.0
            ):
                start_point = JointTrajectoryPoint()
                start_point.positions = current_positions
                start_point.velocities = current_velocities
                _set_duration(start_point, start_delay)
                points.append(start_point)
            else:
                self.get_logger().warning(
                    "Ready trajectory has no fresh current joint start point; "
                    "controller may reject the goal"
                )
                start_delay = 0.0
            point = JointTrajectoryPoint()
            point.positions = positions
            point.velocities = [0.0] * len(positions)
            _set_duration(point, duration + start_delay)
            points.append(point)
            goal.trajectory.points = points
            _set_duration(goal.goal_time_tolerance, self._ready_goal_time_tolerance)
            future = self._ready_client.send_goal_async(goal)
            if not _wait_future(future, 2.0):
                raise RuntimeError("ready trajectory goal send timed out")
            handle = future.result()
            if handle is None or not handle.accepted:
                raise RuntimeError(
                    f"ready trajectory goal rejected by {self._ready_action}; "
                    "check controller state, joint limits, and the saved ready pose"
                )
            result_future = handle.get_result_async()
            if not _wait_future(result_future, duration + start_delay + 2.0):
                raise RuntimeError("ready trajectory timed out")
            result = result_future.result()
            if result is None:
                raise RuntimeError("ready trajectory timed out")
            error_code = int(result.result.error_code)
            if error_code != 0:
                raise RuntimeError(f"ready trajectory failed: error_code={error_code}")
        finally:
            if attempted_ready_switch and self._ready_restore_controllers:
                try:
                    self._switch_ready_controllers(enable_ready=False)
                except Exception as error:
                    self.get_logger().warning(
                        f"Ready controller restore failed: {error}"
                    )
        rotation_calibrated = False
        try:
            pose = payload.get("pose") if isinstance(payload, dict) else None
            if isinstance(pose, dict):
                web_orientation = _pose_orientation(pose)
                _tcp_position, tcp_orientation = self._current_tcp_pose()
                self._rotation_calibration = {
                    "web_orientation": web_orientation,
                    "tcp_orientation": tcp_orientation,
                    "hand_to_tcp": _normalize_quaternion(
                        _quaternion_multiply(
                            _quaternion_conjugate(tcp_orientation), web_orientation
                        )
                    ),
                }
                self._reset_incremental_pose_tracking()
                rotation_calibrated = True
        except Exception as error:
            self.get_logger().warning(f"Ready rotation calibration skipped: {error}")
        self.get_logger().info(f"Moved to ready joint state from {self._ready_state_file}")
        return {
            "ready_path": str(self._ready_state_file),
            "joint_names": list(self._joint_names),
            "positions": positions,
            "rotation_calibrated": rotation_calibrated,
        }

    def _publish(self) -> None:
        with self._lock:
            command = self._controller.command_for_time(time.monotonic())
            if (
                not command.enabled
                and self._control_mode == "incremental_pose"
                and command.reason not in ("anchored", "reanchored")
            ):
                self._reset_incremental_pose_tracking()
            frame_id = self._controller.config.frame_id
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = frame_id
        (
            message.twist.linear.x,
            message.twist.linear.y,
            message.twist.linear.z,
        ) = command.linear
        (
            message.twist.angular.x,
            message.twist.angular.y,
            message.twist.angular.z,
        ) = command.angular
        self._publisher.publish(message)
        if command.reason != self._last_reason:
            self.get_logger().info(f"Teleop state: {command.reason}, enabled={command.enabled}")
            self._last_reason = command.reason

    def destroy_node(self) -> bool:
        """Publish a final zero command and stop the web thread."""
        with self._lock:
            self._controller.stop("shutdown")
        try:
            self._publish()
        except Exception as error:
            self.get_logger().warning(f"Final zero publish skipped during shutdown: {error}")
        self._gripper.stop()
        if self._recorder is not None:
            self._recorder.stop()
        self._server.stop()
        return super().destroy_node()


def _sequence_value(values: Any, index: int) -> float:
    try:
        return float(values[index])
    except Exception:
        return 0.0


def _packet_pose(packet: Dict[str, Any]) -> tuple[Vector3, Quaternion]:
    pose = packet.get("pose")
    if not isinstance(pose, dict):
        raise ValueError("packet has no pose")
    position = pose.get("position")
    orientation = pose.get("orientation")
    if not isinstance(position, dict) or not isinstance(orientation, dict):
        raise ValueError("packet pose is incomplete")
    return (
        (
            float(position["x"]),
            float(position["y"]),
            float(position["z"]),
        ),
        _pose_orientation(pose),
    )


def _pose_orientation(pose: Dict[str, Any]) -> Quaternion:
    orientation = pose.get("orientation")
    if not isinstance(orientation, dict):
        raise ValueError("pose orientation is missing")
    return _normalize_quaternion(
        (
            float(orientation["x"]),
            float(orientation["y"]),
            float(orientation["z"]),
            float(orientation["w"]),
        )
    )


def _quaternion_delta_local(anchor: Quaternion, current: Quaternion) -> Quaternion:
    if sum(left * right for left, right in zip(anchor, current)) < 0.0:
        current = tuple(-component for component in current)  # type: ignore[assignment]
    return _normalize_quaternion(
        _quaternion_multiply(_quaternion_conjugate(anchor), current)
    )


def _scale_quaternion_delta(delta: Quaternion, scale: float) -> Quaternion:
    rotvec = _rotation_vector((0.0, 0.0, 0.0, 1.0), delta)
    return _quaternion_from_rotvec(
        tuple(component * scale for component in rotvec)  # type: ignore[arg-type]
    )


def _change_quaternion_basis(delta: Quaternion, basis: Quaternion) -> Quaternion:
    return _normalize_quaternion(
        _quaternion_multiply(
            _quaternion_multiply(basis, delta),
            _quaternion_conjugate(basis),
        )
    )


def _quaternion_from_rotvec(vector: Vector3) -> Quaternion:
    angle = sum(component * component for component in vector) ** 0.5
    if angle < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    half = 0.5 * angle
    scale = math.sin(half) / angle
    return _normalize_quaternion(
        (
            vector[0] * scale,
            vector[1] * scale,
            vector[2] * scale,
            math.cos(half),
        )
    )


def _set_duration(message: Any, seconds: float) -> None:
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    duration = getattr(message, "time_from_start", message)
    duration.sec = whole
    duration.nanosec = int((seconds - whole) * 1e9)


def _wait_future(future: Any, timeout: float) -> bool:
    event = threading.Event()
    future.add_done_callback(lambda _future: event.set())
    return event.wait(timeout=max(0.1, float(timeout)))


def main(args: Optional[list[str]] = None) -> None:
    """Run the Quest 3 WebXR ROS node."""
    rclpy.init(args=args)
    node: Optional[Quest3WebXRTeleop] = None
    try:
        node = Quest3WebXRTeleop()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
