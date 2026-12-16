"""Reuse the project's MoveIt launch while removing its legacy camera owner."""

import ast
import atexit
import os
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch.actions import GroupAction
import yaml


def rviz_config():
    source = Path(get_package_share_directory('franka_moveit_config')) / 'rviz' / 'moveit.rviz'
    config = yaml.safe_load(source.read_text())
    displays = config['Visualization Manager']['Displays']
    for display in displays:
        if display.get('Name') == 'CASCADE Foreground':
            display['Enabled'] = display['Value'] = False

    def topic(value, reliability):
        return {'Value': value, 'Reliability Policy': reliability,
                'Durability Policy': 'Volatile', 'History Policy': 'Keep Last', 'Depth': 5}

    def cloud(name, path, color):
        return {'Class': 'rviz_default_plugins/PointCloud2', 'Name': name,
                'Enabled': False, 'Value': False, 'Topic': topic(path, 'Best Effort'),
                'Color Transformer': 'FlatColor', 'Position Transformer': 'XYZ',
                'Color': color, 'Style': 'Flat Squares', 'Size (m)': 0.005, 'Alpha': 1}

    base = '/cascade/perception/obstacles/'
    displays.extend([
        cloud('CASCADE Filtered obstacles', base + 'self_filtered_cloud', '255; 80; 0'),
        cloud('CASCADE Removed robot', base + 'robot_points', '0; 255; 0'),
        {'Class': 'rviz_default_plugins/MarkerArray', 'Name': 'CASCADE Obstacle spheres',
         'Enabled': True, 'Value': True, 'Topic': topic(base + 'spheres', 'Reliable')},
    ])
    with tempfile.NamedTemporaryFile(mode='w', suffix='.rviz', prefix='cascade_', delete=False) as out:
        yaml.safe_dump(config, out, sort_keys=False)
        path = out.name
    atexit.register(lambda: os.path.exists(path) and os.unlink(path))
    return path


class RewriteMoveIt(ast.NodeTransformer):
    def __init__(self, config):
        self.config = config
        self.camera_count = 0
        self.rviz_count = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        is_node = ((isinstance(node.func, ast.Name) and node.func.id == 'Node') or
                   (isinstance(node.func, ast.Attribute) and node.func.attr == 'Node'))
        if not is_node:
            return node
        executable = next((kw.value.value for kw in node.keywords if kw.arg == 'executable'
                           and isinstance(kw.value, ast.Constant)), None)
        if executable == 'ttt_camera_node':
            self.camera_count += 1
            return ast.copy_location(ast.Call(func=ast.Name(id='_cascade_noop', ctx=ast.Load()),
                                              args=[], keywords=[]), node)
        if executable == 'rviz2':
            self.rviz_count += 1
            if self.config:
                args = next((kw for kw in node.keywords if kw.arg == 'arguments'), None)
                value = ast.Name(id='_cascade_rviz_config', ctx=ast.Load())
                if args is None:
                    node.keywords.append(ast.keyword(arg='arguments', value=ast.List(
                        elts=[ast.Constant('-d'), value], ctx=ast.Load())))
                elif isinstance(args.value, ast.List):
                    elements = args.value.elts
                    index = next((i for i, e in enumerate(elements) if isinstance(e, ast.Constant)
                                  and e.value == '-d'), None)
                    if index is not None and index + 1 < len(elements):
                        elements[index + 1] = value
                    else:
                        elements[:0] = [ast.Constant('-d'), value]
                else:
                    raise RuntimeError('MoveIt RViz arguments have an unsupported format.')
        return node


def generate_launch_description():
    original = Path(get_package_share_directory('franka_moveit_config')) / 'launch' / 'moveit.launch.py'
    tree = ast.parse(original.read_text(), filename=str(original))
    try:
        config = rviz_config()
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        print(f'CASCADE: could not prepare RViz config ({error}); using original config.')
        config = None
    rewrite = RewriteMoveIt(config)
    tree = ast.fix_missing_locations(rewrite.visit(tree))
    if rewrite.camera_count != 1:
        raise RuntimeError('Expected one Node(executable="ttt_camera_node") in MoveIt launch. '
                           'Check the launch structure before starting both camera stacks.')
    if rewrite.rviz_count != 1:
        print('CASCADE: RViz node was not uniquely identified. Add sphere display manually.')
    namespace = {'__file__': str(original), '__name__': 'cascade_wrapped_moveit',
                 '_cascade_noop': lambda: GroupAction(actions=[]), '_cascade_rviz_config': config}
    exec(compile(tree, str(original), 'exec'), namespace)
    return namespace['generate_launch_description']()
