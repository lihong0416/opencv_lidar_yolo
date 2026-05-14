from setuptools import find_packages, setup
from glob import glob
import os
package_name = 'algl_stack_scan_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='RTG堆场扫描算法节点',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'algl_stack_scan_node = algl_stack_scan_package.main:main'
        ],
    },
)
