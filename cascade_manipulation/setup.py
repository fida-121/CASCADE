from setuptools import find_packages, setup

package_name = 'cascade_manipulation'

setup(
    name=package_name,
    version='0.0.0',

    packages=find_packages(exclude=['test']),

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),
        (
            'share/' + package_name,
            ['package.xml']
        ),
        (
            'share/' + package_name + '/urdf',
            ['urdf/panda_arm.urdf']
        ),
    ],

    install_requires=['setuptools'],
    zip_safe=True,

    maintainer='CASCADE Development Team',
    maintainer_email='zainalizahid471@gmail.com',

    description='Cartesian manipulation and motion planning for CASCADE',
    license='TODO: License declaration',

    extras_require={
        'test': ['pytest'],
    },

    entry_points={
        'console_scripts': [
            'cartesian_moveit_server = cascade_manipulation.cartesian_moveit_server:main',
            'pick_place_server = cascade_manipulation.pick_place_server:main',
            'pick_from_camera_node = cascade_manipulation.pick_from_camera_node:main',
            'camera_node = cascade_manipulation.camera_node:main',
            'ps_sequencer = cascade_manipulation.ps_sequencer:main',
            'ttt_camera_node = cascade_manipulation.ttt_camera_node:main',
            'ttt_game_node = cascade_manipulation.ttt_game_node:main',
        ],
    },
)
