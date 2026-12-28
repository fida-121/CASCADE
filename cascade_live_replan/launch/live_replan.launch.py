"""Augment CASCADE's existing MoveIt launch and keep its robot configuration."""
import ast
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetLaunchConfiguration
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def installed(package, *parts):
    return Path(get_package_share_directory(package)).joinpath(*parts)


class AddParameters(ast.NodeTransformer):
    def __init__(self):
        self.matches = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        executable = next((kw.value.value for kw in node.keywords
                           if kw.arg == 'executable' and isinstance(kw.value, ast.Constant)), None)
        package = next((kw.value.value for kw in node.keywords
                        if kw.arg == 'package' and isinstance(kw.value, ast.Constant)), None)
        if executable in ('cartesian_moveit_server', 'pick_place_server', 'ps_sequencer'):
            return ast.copy_location(ast.Call(func=ast.Name(id='_cascade_noop', ctx=ast.Load()),
                                              args=[], keywords=[]), node)
        if (package, executable) != ('moveit_ros_move_group', 'move_group'):
            return node
        params = next((kw for kw in node.keywords if kw.arg == 'parameters'), None)
        if params is None:
            raise RuntimeError('Expected MoveIt Node parameters in the original launch.')
        additions = ast.Name(id='_cascade_replan_parameters', ctx=ast.Load())
        # A dictionary comes last so the new settings override earlier launch settings.
        params.value = ast.BinOp(left=ast.Call(func=ast.Name(id='list', ctx=ast.Load()),
                                             args=[params.value], keywords=[]),
                                 op=ast.Add(), right=ast.List(elts=[additions], ctx=ast.Load()))
        self.matches += 1
        return node


def moveit_launch(parameters):
    original = installed('franka_moveit_config', 'launch', 'moveit.launch.py')
    rewrite = AddParameters()
    tree = ast.fix_missing_locations(rewrite.visit(ast.parse(original.read_text())))
    if rewrite.matches != 1:
        raise RuntimeError('Expected exactly one MoveIt move_group Node in the installed launch.')
    wrapper_path = installed('cascade_obstacle_pipeline', 'launch', 'moveit_without_legacy.launch.py')
    wrapper = {'__file__': str(wrapper_path), '__name__': 'cascade_replan_wrapper'}
    exec(compile(wrapper_path.read_text(), str(wrapper_path), 'exec'), wrapper)
    rviz = wrapper['rviz_config']()
    config = yaml.safe_load(Path(rviz).read_text())
    manager = config['Visualization Manager']
    manager['Global Options']['Fixed Frame'] = 'panda_link0'
    for display in manager['Displays']:
        if display.get('Class') == 'moveit_rviz_plugin/MotionPlanning':
            display.update({
                'Enabled': True, 'Value': True,
                'Planning Scene Topic': '/monitored_planning_scene',
            })
            display.setdefault('Planned Path', {})['Trajectory Topic'] = '/display_planned_path'
            break
    else:
        manager['Displays'].append({
            'Class': 'moveit_rviz_plugin/MotionPlanning', 'Name': 'MotionPlanning',
            'Enabled': True, 'Value': True, 'Planning Scene Topic': '/monitored_planning_scene',
            'Robot Description': 'robot_description',
            'Planned Path': {'Trajectory Topic': '/display_planned_path'},
        })
    Path(rviz).write_text(yaml.safe_dump(config, sort_keys=False))
    legacy = wrapper['RewriteMoveIt'](rviz)
    tree = ast.fix_missing_locations(legacy.visit(tree))
    if legacy.camera_count != 1:
        raise RuntimeError('Expected one legacy camera node in the installed MoveIt launch.')
    wrapper['_cascade_rviz_config'] = rviz
    from launch.actions import GroupAction
    wrapper.update(__file__=str(original), _cascade_noop=lambda: GroupAction(actions=[]),
                   _cascade_replan_parameters=parameters)
    exec(compile(tree, str(original), 'exec'), wrapper)
    return wrapper['generate_launch_description']().entities


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)
    mode = arg('mode')
    source = arg('map_source')
    pipeline = arg('pipeline')
    if mode not in ('real_plan_only', 'real_controller_test', 'real_execute', 'fake_execute'):
        raise RuntimeError('mode must be real_plan_only, real_controller_test, real_execute or fake_execute.')
    fake_hardware = mode == 'fake_execute'
    real_execute = mode == 'real_execute'
    controller_test = mode == 'real_controller_test'
    if source not in ('depth', 'external', 'spheres'):
        raise RuntimeError('map_source must be depth, external or spheres.')
    if pipeline not in ('chomp', 'ompl_chomp'):
        raise RuntimeError('pipeline must be chomp or ompl_chomp.')
    if not fake_hardware and not arg('robot_ip'):
        raise RuntimeError(f'Set robot_ip for {mode} mode.')
    if source == 'external' and not arg('octomap_topic').startswith('/'):
        raise RuntimeError('Set octomap_topic to the existing absolute topic name.')
    fixture = source == 'external' and arg('octomap_topic') == '/cascade/replan/test_octomap'
    if fixture and not fake_hardware:
        raise RuntimeError('The synthetic map topic is restricted to fake_execute.')
    if source == 'spheres' or controller_test or real_execute:
        domain = '42' if fake_hardware else '43'
        if os.environ.get('ROS_DOMAIN_ID') != domain or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
            raise RuntimeError(f'{mode} requires ROS domain {domain} and localhost only.')
    guard = (fake_hardware and not fixture) or real_execute
    share = installed('cascade_live_replan')
    chomp = yaml.safe_load((share / 'config/chomp.yaml').read_text())
    parameters = {
        'publish_planning_scene': True, 'publish_geometry_updates': True,
        'publish_state_updates': True, 'publish_transforms_updates': True,
        'allow_trajectory_execution': fake_hardware or controller_test or real_execute,
        'planning_pipelines': ['ompl'] if pipeline == 'ompl_chomp' else ['ompl', 'chomp'],
        'default_planning_pipeline': 'chomp' if pipeline == 'chomp' else 'ompl',
        'chomp': chomp,
    }
    if pipeline == 'ompl_chomp':
        # The standalone CHOMP plugin reads this setting too, but cannot supply a seed.
        # In hybrid mode only OMPL is exposed, and the adapter supplies its trajectory.
        parameters['ompl.request_adapters'] = (
            chomp['request_adapters'] + ' chomp/OptimizerAdapter')
        chomp['trajectory_initialization_method'] = 'fillTrajectory'
    if fake_hardware:
        parameters.update(yaml.safe_load((share / 'config/fake_moveit_controller.yaml').read_text()))
    if source == 'depth':
        parameters.update(yaml.safe_load((share / 'config/sensors_3d.yaml').read_text()))
    else:
        parameters.update({'octomap_frame': 'panda_link0', 'sensors': ['']})
    from launch.actions import IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    entities = [
        SetLaunchConfiguration('use_fake_hardware', str(fake_hardware).lower()),
        SetLaunchConfiguration('use_sim', 'false'),
        SetLaunchConfiguration('load_gripper', 'true'),
        *moveit_launch(parameters),
    ]
    if source in ('depth', 'spheres') and arg('start_camera') == 'true':
        perception = installed('cascade_bringup', 'launch/perception.launch.py')
        entities.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(perception)),
            launch_arguments={'with_fake_robot': 'false', 'publish_debug_image': 'false'}.items()))
    if source == 'spheres':
        if arg('start_obstacle_pipeline') == 'true':
            obstacle_launch = installed('cascade_obstacle_pipeline', 'launch/obstacle_pipeline.launch.py')
            entities.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(obstacle_launch))))
        entities.append(Node(package='cascade_live_replan', executable='sphere_octomap',
                             name='cascade_sphere_octomap', output='screen',
                             parameters=[{'use_real_hardware_domain': not fake_hardware}]))
    entities.append(Node(
        package='cascade_live_replan', executable='map_input.py', name='cascade_map_input',
        output='screen', parameters=[{'mode': source, 'octomap_topic': arg('octomap_topic'),
                                       'clearance_guard': guard}]))
    zones_file = arg('zones_file').strip()
    if not zones_file:
        zones_file = str(share / ('config/real_speed_zones.yaml' if not fake_hardware else 'config/speed_zones.yaml'))
    if not controller_test:
        entities.append(Node(
            package='cascade_live_replan', executable='replanner', name='cascade_replanner',
            output='screen', parameters=[zones_file, {
                'execute_mock': fake_hardware,
                'execute_real': real_execute,
                'clearance_guard': guard,
                'soft_brake_enabled': real_execute,
                'pipeline_id': 'ompl' if pipeline == 'ompl_chomp' else 'chomp',
                'pipeline_label': pipeline,
            }]))
    return entities


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='fake_execute'),
        DeclareLaunchArgument('robot_ip', default_value=''),
        DeclareLaunchArgument('pipeline', default_value='ompl_chomp'),
        DeclareLaunchArgument('start_obstacle_pipeline', default_value='true'),
        DeclareLaunchArgument('map_source', default_value='depth'),
        DeclareLaunchArgument('octomap_topic', default_value=''),
        DeclareLaunchArgument('start_camera', default_value='true'),
        DeclareLaunchArgument('zones_file', default_value=''),
        OpaqueFunction(function=start),
    ])
