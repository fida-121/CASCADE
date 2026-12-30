import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('cascade_obstacle_pipeline')
    workspace = os.environ.get('CASCADE_WS', os.path.expanduser('~/cascade_ws'))
    tools = LaunchConfiguration('tools_dir')
    return LaunchDescription([
        DeclareLaunchArgument('tools_dir', default_value=os.path.join(workspace, 'src', 'tools')),
        DeclareLaunchArgument('roi_config', default_value=os.path.join(share, 'config', 'workspace_roi.yaml')),
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', 'pipeline.yaml')),
        DeclareLaunchArgument('metric_file', default_value=os.path.join(share, 'config', 'metric_workspace.yaml')),
        ExecuteProcess(
            cmd=[sys.executable, PathJoinSubstitution([tools, 'depth_obstacle_node.py']),
                 '--ros-args', '--params-file', LaunchConfiguration('params_file'),
                 '--params-file', LaunchConfiguration('metric_file'),
                 '-p', ['roi_config:=', LaunchConfiguration('roi_config')]],
            output='screen', name='cascade_depth_obstacle_process',
        ),
        Node(package='cascade_obstacle_pipeline', executable='robot_self_filter_node',
             output='screen',
             parameters=[{
                 'padding_m': 0.035,
                 'hand_padding_m': 0.065,
                 'shadow_padding_m': 0.035,
             }]),
        Node(
            package='cascade_obstacle_pipeline',
            executable='obstacle_sphere_node',
            output='screen',
            parameters=[{
                'sphere_min_persistence_s': 0.15,
                'sphere_min_observations': 2,
            }],
        ),
    ])

