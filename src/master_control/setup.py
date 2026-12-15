from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'master_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kristian',
    maintainer_email='kristian.higdem@hotmail.com',
    description='Observer, velocity controllers and thrust allocation for Voyager',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'thrust_allocation_node = master_control.thrust_allocation_node:main',
            'observer_node = master_control.observer_node:main',
            'velocity_controller_node = master_control.velocity_controller_node:main',
            'kinematic_controller_node = master_control.kinematic_controller_node:main',
        ],
    },
)
