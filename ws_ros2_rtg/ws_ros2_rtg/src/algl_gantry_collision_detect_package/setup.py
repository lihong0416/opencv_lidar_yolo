from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'algl_gantry_collision_detect_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools',
                      'rtg_dao_package'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'algl_gantry_collision_detect_node = algl_gantry_collision_detect_package.main:main',
            'algl_gantry_collision_area1_node = algl_gantry_collision_detect_package.area1_main:main',
            'algl_gantry_collision_area2_node = algl_gantry_collision_detect_package.area2_main:main',
            'algl_gantry_collision_area3_node = algl_gantry_collision_detect_package.area3_main:main',
            'algl_gantry_collision_area4_node = algl_gantry_collision_detect_package.area4_main:main',
            'algl_gantry_collision_detect_node_test = algl_gantry_collision_detect_package.algl_gantry_collision_detect_node_test:run_single_node',
            'algl_gantry_collision_area1_node_v1_1 = algl_gantry_collision_detect_package.main_v1_1:main_area1',
            'algl_gantry_collision_area2_node_v1_1 = algl_gantry_collision_detect_package.main_v1_1:main_area2',
            'algl_gantry_collision_area3_node_v1_1 = algl_gantry_collision_detect_package.main_v1_1:main_area3',
            'algl_gantry_collision_area4_node_v1_1 = algl_gantry_collision_detect_package.main_v1_1:main_area4',
            'algl_gantry_collision_detect_node_v2 = algl_gantry_collision_detect_package.main:main_v2',
            'algl_gantry_side_truck_detect_node_v2 = algl_gantry_collision_detect_package.main:main_truck_v2',
        ],
    },
)
