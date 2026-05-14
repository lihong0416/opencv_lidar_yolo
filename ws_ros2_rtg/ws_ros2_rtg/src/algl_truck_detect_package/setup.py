from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'algl_truck_detect_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'weights'), glob('algl_truck_detect_package/weights/*.pt'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='集卡检测节点',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'algl_truck_detect_node_v1_1 = algl_truck_detect_package.main_v1_1:main',
            'video_test = algl_truck_detect_package.test.test_main_v1_1:main'
        ],
    },
)
