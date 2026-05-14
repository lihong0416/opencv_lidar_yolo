from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'algl_stack_land_detect_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='箱角线检测节点',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'algl_stack_land_detect_node = algl_stack_land_detect_package.main:main',
            'algl_stack_land_detect_node_v2 = algl_stack_land_detect_package.main:main_v2',
            'algl_stack_land_detect_3m_node = algl_stack_land_detect_package.main:main_3m',
            'algl_stack_land_laser_detect_node = algl_stack_land_detect_package.main_laser:main',
            '3m_test = algl_stack_land_detect_package.main:main_3m_test',
        ],
    },
)
