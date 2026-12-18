"""FR3 + gripper + cartesian_stream_controller (active: the robot holds its pose)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    controllers = PathJoinSubstitution(
        [FindPackageShare('franka_stream'), 'config', 'controllers.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='172.16.0.2'),
        DeclareLaunchArgument('load_gripper', default_value='true'),
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare('franka_bringup'), 'launch', 'franka.launch.py']),
            launch_arguments={
                'robot_type': 'fr3',
                'robot_ip': LaunchConfiguration('robot_ip'),
                'load_gripper': LaunchConfiguration('load_gripper'),
                'controllers_yaml': controllers,
            }.items(),
        ),
        Node(package='controller_manager', executable='spawner', output='screen',
             arguments=['cartesian_stream_controller', '--controller-manager-timeout', '30']),
    ])
