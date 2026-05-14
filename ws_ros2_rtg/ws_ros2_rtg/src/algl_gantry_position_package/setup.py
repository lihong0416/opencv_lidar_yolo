from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'algl_gantry_position_package'

setup(
    name=package_name,
    version='0.0.0',
    include_package_data=True,
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name), glob('algl_gantry_position_package/*.json'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='大车定位节点',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'algl_gantry_position_node = algl_gantry_position_package.main:main',
            'algl_gantry_position_node_new = algl_gantry_position_package.main_new:main',
            'baynumTest = algl_gantry_position_package.baynumTest:main'
        ],
    },
)
