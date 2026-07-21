"""Launch the Quest 3 WebXR teleoperation bridge."""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.actions import DeclareLaunchArgument


def generate_launch_description():
    """Create launch arguments and the bridge node action."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("certfile", default_value=""),
            DeclareLaunchArgument("keyfile", default_value=""),
            DeclareLaunchArgument(
                "config_file",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("quest3_ur5e_teleop"),
                        "config",
                        "teleop.yaml",
                    ]
                ),
            ),
            DeclareLaunchArgument("frame_id", default_value="base_link"),
            DeclareLaunchArgument("tcp_frame", default_value="tool0"),
            DeclareLaunchArgument("hand", default_value="right"),
            DeclareLaunchArgument("control_mode", default_value="incremental_pose"),
            DeclareLaunchArgument("pose_linear_gain", default_value="18.0"),
            DeclareLaunchArgument("pose_angular_gain", default_value="26.0"),
            DeclareLaunchArgument("pose_linear_smoothing", default_value="0.08"),
            DeclareLaunchArgument("pose_angular_smoothing", default_value="0.08"),
            DeclareLaunchArgument("pose_linear_feedforward", default_value="2.4"),
            DeclareLaunchArgument("pose_linear_feedforward_smoothing", default_value="0.35"),
            DeclareLaunchArgument("pose_linear_error_limit", default_value="0.0"),
            DeclareLaunchArgument("pose_linear_settle_error", default_value="0.002"),
            DeclareLaunchArgument("pose_linear_settle_time", default_value="0.12"),
            DeclareLaunchArgument("pose_max_linear_accel", default_value="3.0"),
            DeclareLaunchArgument("pose_max_angular_accel", default_value="8.0"),
            DeclareLaunchArgument("pose_angular_feedforward", default_value="2.8"),
            DeclareLaunchArgument("pose_rotation_mapping", default_value="base_rotvec"),
            DeclareLaunchArgument("incremental_position_scale", default_value="1.0"),
            DeclareLaunchArgument("incremental_rotation_scale", default_value="1.0"),
            DeclareLaunchArgument("hand_stationary_linear_epsilon", default_value="0.00035"),
            DeclareLaunchArgument("hand_stationary_angular_epsilon", default_value="0.001"),
            DeclareLaunchArgument("hand_stationary_hold_time", default_value="0.04"),
            DeclareLaunchArgument("tf_lookup_timeout", default_value="0.03"),
            DeclareLaunchArgument("server_port", default_value="8443"),
            DeclareLaunchArgument("gripper_enabled", default_value="false"),
            DeclareLaunchArgument("gripper_port", default_value="/dev/ttyUSB0"),
            DeclareLaunchArgument("gripper_protocol", default_value="robotiq_2f"),
            DeclareLaunchArgument("gripper_baudrate", default_value="115200"),
            DeclareLaunchArgument("gripper_slave_id", default_value="9"),
            DeclareLaunchArgument("gripper_trigger_threshold", default_value="0.05"),
            DeclareLaunchArgument("gripper_mode", default_value="proportional"),
            DeclareLaunchArgument("gripper_open_position", default_value="0"),
            DeclareLaunchArgument("gripper_close_position", default_value="255"),
            DeclareLaunchArgument("gripper_position_min_delta", default_value="4"),
            DeclareLaunchArgument("gripper_speed", default_value="128"),
            DeclareLaunchArgument("gripper_force", default_value="80"),
            DeclareLaunchArgument("gripper_min_interval", default_value="0.05"),
            DeclareLaunchArgument("gripper_serial_open_command", default_value=""),
            DeclareLaunchArgument("gripper_serial_close_command", default_value=""),
            DeclareLaunchArgument("lerobot_enabled", default_value="true"),
            DeclareLaunchArgument(
                "lerobot_root",
                default_value="/home/robot/quest_ur5e_ws/lerobot_datasets",
            ),
            DeclareLaunchArgument("lerobot_repo_id", default_value="local/quest3_ur5e"),
            DeclareLaunchArgument("lerobot_fps", default_value="30.0"),
            DeclareLaunchArgument("lerobot_require_official", default_value="true"),
            DeclareLaunchArgument("joint_state_topic", default_value="/joint_states"),
            DeclareLaunchArgument(
                "ready_state_file",
                default_value="/home/robot/.quest3_ur5e_teleop/ready_joint_state.json",
            ),
            DeclareLaunchArgument(
                "ready_trajectory_action",
                default_value="/scaled_joint_trajectory_controller/follow_joint_trajectory",
            ),
            DeclareLaunchArgument("ready_motion_duration", default_value="3.0"),
            DeclareLaunchArgument("ready_start_delay", default_value="0.2"),
            DeclareLaunchArgument("ready_goal_time_tolerance", default_value="1.0"),
            DeclareLaunchArgument("ready_switch_controllers", default_value="true"),
            DeclareLaunchArgument("ready_restore_controllers", default_value="true"),
            DeclareLaunchArgument(
                "controller_manager_switch_service",
                default_value="/controller_manager/switch_controller",
            ),
            DeclareLaunchArgument("camera_device", default_value="auto"),
            DeclareLaunchArgument("camera_width", default_value="640"),
            DeclareLaunchArgument("camera_height", default_value="480"),
            DeclareLaunchArgument("camera_fps", default_value="30.0"),
            Node(
                package="quest3_ur5e_teleop",
                executable="quest3_ur5e_bridge",
                name="quest3_ur5e_teleop",
                output="screen",
                parameters=[
                    LaunchConfiguration("config_file"),
                    {
                        "certfile": LaunchConfiguration("certfile"),
                        "keyfile": LaunchConfiguration("keyfile"),
                        "frame_id": LaunchConfiguration("frame_id"),
                        "tcp_frame": LaunchConfiguration("tcp_frame"),
                        "hand": LaunchConfiguration("hand"),
                        "control_mode": LaunchConfiguration("control_mode"),
                        "pose_linear_gain": ParameterValue(
                            LaunchConfiguration("pose_linear_gain"),
                            value_type=float,
                        ),
                        "pose_angular_gain": ParameterValue(
                            LaunchConfiguration("pose_angular_gain"),
                            value_type=float,
                        ),
                        "pose_linear_smoothing": ParameterValue(
                            LaunchConfiguration("pose_linear_smoothing"),
                            value_type=float,
                        ),
                        "pose_angular_smoothing": ParameterValue(
                            LaunchConfiguration("pose_angular_smoothing"),
                            value_type=float,
                        ),
                        "pose_linear_feedforward": ParameterValue(
                            LaunchConfiguration("pose_linear_feedforward"),
                            value_type=float,
                        ),
                        "pose_linear_feedforward_smoothing": ParameterValue(
                            LaunchConfiguration("pose_linear_feedforward_smoothing"),
                            value_type=float,
                        ),
                        "pose_linear_error_limit": ParameterValue(
                            LaunchConfiguration("pose_linear_error_limit"),
                            value_type=float,
                        ),
                        "pose_linear_settle_error": ParameterValue(
                            LaunchConfiguration("pose_linear_settle_error"),
                            value_type=float,
                        ),
                        "pose_linear_settle_time": ParameterValue(
                            LaunchConfiguration("pose_linear_settle_time"),
                            value_type=float,
                        ),
                        "pose_max_linear_accel": ParameterValue(
                            LaunchConfiguration("pose_max_linear_accel"),
                            value_type=float,
                        ),
                        "pose_max_angular_accel": ParameterValue(
                            LaunchConfiguration("pose_max_angular_accel"),
                            value_type=float,
                        ),
                        "pose_angular_feedforward": ParameterValue(
                            LaunchConfiguration("pose_angular_feedforward"),
                            value_type=float,
                        ),
                        "pose_rotation_mapping": LaunchConfiguration(
                            "pose_rotation_mapping"
                        ),
                        "incremental_position_scale": ParameterValue(
                            LaunchConfiguration("incremental_position_scale"),
                            value_type=float,
                        ),
                        "incremental_rotation_scale": ParameterValue(
                            LaunchConfiguration("incremental_rotation_scale"),
                            value_type=float,
                        ),
                        "hand_stationary_linear_epsilon": ParameterValue(
                            LaunchConfiguration("hand_stationary_linear_epsilon"),
                            value_type=float,
                        ),
                        "hand_stationary_angular_epsilon": ParameterValue(
                            LaunchConfiguration("hand_stationary_angular_epsilon"),
                            value_type=float,
                        ),
                        "hand_stationary_hold_time": ParameterValue(
                            LaunchConfiguration("hand_stationary_hold_time"),
                            value_type=float,
                        ),
                        "tf_lookup_timeout": ParameterValue(
                            LaunchConfiguration("tf_lookup_timeout"),
                            value_type=float,
                        ),
                        "gripper_enabled": ParameterValue(
                            LaunchConfiguration("gripper_enabled"),
                            value_type=bool,
                        ),
                        "gripper_port": LaunchConfiguration("gripper_port"),
                        "gripper_protocol": LaunchConfiguration("gripper_protocol"),
                        "gripper_baudrate": ParameterValue(
                            LaunchConfiguration("gripper_baudrate"),
                            value_type=int,
                        ),
                        "gripper_slave_id": ParameterValue(
                            LaunchConfiguration("gripper_slave_id"),
                            value_type=int,
                        ),
                        "gripper_trigger_threshold": ParameterValue(
                            LaunchConfiguration("gripper_trigger_threshold"),
                            value_type=float,
                        ),
                        "gripper_mode": LaunchConfiguration("gripper_mode"),
                        "gripper_open_position": ParameterValue(
                            LaunchConfiguration("gripper_open_position"),
                            value_type=int,
                        ),
                        "gripper_close_position": ParameterValue(
                            LaunchConfiguration("gripper_close_position"),
                            value_type=int,
                        ),
                        "gripper_position_min_delta": ParameterValue(
                            LaunchConfiguration("gripper_position_min_delta"),
                            value_type=int,
                        ),
                        "gripper_speed": ParameterValue(
                            LaunchConfiguration("gripper_speed"),
                            value_type=int,
                        ),
                        "gripper_force": ParameterValue(
                            LaunchConfiguration("gripper_force"),
                            value_type=int,
                        ),
                        "gripper_min_interval": ParameterValue(
                            LaunchConfiguration("gripper_min_interval"),
                            value_type=float,
                        ),
                        "gripper_serial_open_command": LaunchConfiguration(
                            "gripper_serial_open_command"
                        ),
                        "gripper_serial_close_command": LaunchConfiguration(
                            "gripper_serial_close_command"
                        ),
                        "lerobot_enabled": ParameterValue(
                            LaunchConfiguration("lerobot_enabled"),
                            value_type=bool,
                        ),
                        "lerobot_root": LaunchConfiguration("lerobot_root"),
                        "lerobot_repo_id": LaunchConfiguration("lerobot_repo_id"),
                        "lerobot_fps": ParameterValue(
                            LaunchConfiguration("lerobot_fps"), value_type=float
                        ),
                        "lerobot_require_official": ParameterValue(
                            LaunchConfiguration("lerobot_require_official"),
                            value_type=bool,
                        ),
                        "joint_state_topic": LaunchConfiguration("joint_state_topic"),
                        "ready_state_file": LaunchConfiguration("ready_state_file"),
                        "ready_trajectory_action": LaunchConfiguration(
                            "ready_trajectory_action"
                        ),
                        "ready_motion_duration": ParameterValue(
                            LaunchConfiguration("ready_motion_duration"),
                            value_type=float,
                        ),
                        "ready_start_delay": ParameterValue(
                            LaunchConfiguration("ready_start_delay"),
                            value_type=float,
                        ),
                        "ready_goal_time_tolerance": ParameterValue(
                            LaunchConfiguration("ready_goal_time_tolerance"),
                            value_type=float,
                        ),
                        "ready_switch_controllers": ParameterValue(
                            LaunchConfiguration("ready_switch_controllers"),
                            value_type=bool,
                        ),
                        "ready_restore_controllers": ParameterValue(
                            LaunchConfiguration("ready_restore_controllers"),
                            value_type=bool,
                        ),
                        "controller_manager_switch_service": LaunchConfiguration(
                            "controller_manager_switch_service"
                        ),
                        "camera_device": LaunchConfiguration("camera_device"),
                        "camera_width": ParameterValue(
                            LaunchConfiguration("camera_width"), value_type=int
                        ),
                        "camera_height": ParameterValue(
                            LaunchConfiguration("camera_height"), value_type=int
                        ),
                        "camera_fps": ParameterValue(
                            LaunchConfiguration("camera_fps"), value_type=float
                        ),
                        "server_port": ParameterValue(
                            LaunchConfiguration("server_port"), value_type=int
                        ),
                    }
                ],
            ),
        ]
    )
