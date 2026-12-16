from glob import glob
from setuptools import find_packages, setup

package_name = 'cascade_obstacle_pipeline'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={'console_scripts': [
        'robot_self_filter_node = cascade_obstacle_pipeline.robot_self_filter_node:main',
        'obstacle_sphere_node = cascade_obstacle_pipeline.obstacle_sphere_node:main',
        'cascade_demo = cascade_obstacle_pipeline.demo_console:main',
    ]},
)
