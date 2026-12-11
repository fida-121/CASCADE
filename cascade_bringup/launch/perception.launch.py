"""CASCADE perception and optional fake Panda; never launches real hardware."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    defaults = {
        'with_fake_robot': 'true', 'model_complexity': '1',
        'detection_confidence': '0.6', 'tracking_confidence': '0.6',
        'publish_debug_image': 'true', 'width': '1280', 'height': '720',
        'fps': '30', 'association_gate': '0.22', 'lost_timeout': '3.0',
        'prediction_timeout': '0.30', 'reacquisition_gate': '0.40',
        'max_velocity_gap': '0.15', 'ambiguity_margin': '0.015',
        'input_timeout': '0.25',
    }
    args = [DeclareLaunchArgument(k, default_value=v) for k,v in defaults.items()]
    def param(name, kind):
        return ParameterValue(LaunchConfiguration(name), value_type=kind)
    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('franka_moveit_config'), 'launch', 'moveit_fake.launch.py'])),
        condition=IfCondition(LaunchConfiguration('with_fake_robot')))
    static_tf = Node(package='tf2_ros', executable='static_transform_publisher',
                     name='cascade_camera_static_tf', output='screen', arguments=[
        '--x','0.423591640073','--y','0.071138108720','--z','1.190968139821',
        '--qx','0.689868232625','--qy','0.723877726229','--qz','0.009039060238',
        '--qw','0.001074464740','--frame-id','panda_link0',
        '--child-frame-id','cascade_camera_color_optical_frame'])
    camera = Node(package='cascade_perception', executable='camera_publisher', output='screen',
                  parameters=[{k:param(k,int) for k in ('width','height','fps')}])
    hands = Node(package='cascade_perception', executable='hand_tracking_node', output='screen',
                 parameters=[{'max_num_hands':2,'model_complexity':param('model_complexity',int),
                              'detection_confidence':param('detection_confidence',float),
                              'tracking_confidence':param('tracking_confidence',float),
                              'publish_debug_image':param('publish_debug_image',bool)}])
    transform = Node(package='cascade_perception', executable='hand_transform_node', output='screen',
                     parameters=[{k:param(k,float) for k in ('association_gate','lost_timeout',
                                  'max_velocity_gap','ambiguity_margin','input_timeout',
                                  'prediction_timeout','reacquisition_gate')}])
    viz = Node(package='cascade_perception', executable='hand_visualization_node', output='screen')
    return LaunchDescription(args+[robot,static_tf,camera,hands,transform,viz])
