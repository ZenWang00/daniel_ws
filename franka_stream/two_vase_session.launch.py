"""Existing FR3 Cartesian controller with a session-local parameter file."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip',default_value='172.16.0.2'),
        DeclareLaunchArgument('controllers_yaml'),
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare('franka_bringup'),'launch','franka.launch.py']),
            launch_arguments={'robot_type':'fr3','robot_ip':LaunchConfiguration('robot_ip'),
                              'load_gripper':'false',
                              'controllers_yaml':LaunchConfiguration('controllers_yaml')}.items()),
        Node(package='controller_manager',executable='spawner',output='screen',
             arguments=['cartesian_stream_controller','--controller-manager-timeout','30']),
    ])
