import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(package, filename, arguments=None):
    path = os.path.join(get_package_share_directory(package), 'launch', filename)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path), launch_arguments=(arguments or {}).items())


def start(context):
    fake = LaunchConfiguration('use_fake_hardware').perform(context).lower()
    if fake not in ('true', 'false'):
        raise RuntimeError('use_fake_hardware must be true or false.')
    ip = LaunchConfiguration('robot_ip').perform(context).strip()
    if fake == 'false' and not ip:
        raise RuntimeError('Set robot_ip when use_fake_hardware is false.')
    # The MoveIt wrapper suppresses the legacy camera owner before starting CASCADE perception.
    calibration = LaunchConfiguration('cube_calibration_path').perform(context).strip()
    cube_nodes = []
    if calibration:
        calibration = os.path.abspath(os.path.expanduser(calibration))
        if not os.path.isfile(calibration):
            raise RuntimeError(f'Cube calibration file not found: {calibration}')
        cube_nodes.append(Node(
            package='cascade_perception',
            executable='cube_detector_node',
            output='screen',
            parameters=[{'calibration_path': calibration, 'preview_mode': True}],
        ))
    return [
        include('cascade_obstacle_pipeline', 'moveit_without_legacy.launch.py', {
            'robot_ip': ip, 'use_fake_hardware': fake, 'use_sim': 'false', 'load_gripper': 'true',
        }),
        include('cascade_bringup', 'perception.launch.py', {
            'with_fake_robot': 'false', 'model_complexity': '1', 'publish_debug_image': 'false',
        }),
        include('cascade_obstacle_pipeline', 'obstacle_pipeline.launch.py', {
            name: LaunchConfiguration(name).perform(context)
            for name in ('tools_dir', 'roi_config', 'params_file', 'metric_file')
        }),
    ] + cube_nodes


def generate_launch_description():
    share = get_package_share_directory('cascade_obstacle_pipeline')
    workspace = os.environ.get('CASCADE_WS', os.path.expanduser('~/cascade_ws'))
    return LaunchDescription([
        DeclareLaunchArgument('use_fake_hardware', default_value='true'),
        DeclareLaunchArgument('robot_ip', default_value=os.environ.get('ROBOT_IP', '')),
        DeclareLaunchArgument('tools_dir', default_value=os.path.join(workspace, 'src', 'tools')),
        DeclareLaunchArgument('roi_config', default_value=os.path.join(share, 'config', 'workspace_roi.yaml')),
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', 'pipeline.yaml')),
        DeclareLaunchArgument('metric_file', default_value=os.path.join(share, 'config', 'metric_workspace.yaml')),
        DeclareLaunchArgument('cube_calibration_path', default_value=''),
        OpaqueFunction(function=start),
    ])
