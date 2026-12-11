from setuptools import find_packages, setup

package_name = 'cascade_perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='1000',
    maintainer_email='1000@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_publisher = cascade_perception.camera_publisher:main',
            'hand_tracking_node = cascade_perception.hand_tracking_node:main',
            'hand_transform_node = cascade_perception.hand_transform_node:main',
            'hand_visualization_node = cascade_perception.hand_visualization_node:main',
            'cube_detector_node = cascade_perception.cube_detector_node:main',

        ],
    },
)
