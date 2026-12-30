from setuptools import setup

package_name = 'cascade_calibration'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='developer',
    maintainer_email='developer@todo.todo',
    description='Interactive runtime cube HSV calibration GUI for CASCADE.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'live_cube_calibrator = cascade_calibration.live_cube_calibrator:main',
        ],
    },
)
