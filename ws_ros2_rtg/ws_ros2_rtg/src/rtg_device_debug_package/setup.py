from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rtg_device_debug_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*'))
    ],
    install_requires=['setuptools',
                      'rtg_dao_package'],
    zip_safe=True,
    maintainer='xy',
    maintainer_email='xuyang@zhenjue.tech',
    description='RTG设备调试节点',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'rtg_device_debug_node = rtg_device_debug_package.main:main',
            'pavo2_data_saver_node = rtg_device_debug_package.pavo2_data_saver_node:main',
            'pavo2_npy_save_node_40 = rtg_device_debug_package.pavo2_npy_save_node:main_40',
            'pavo2_npy_save_node_41 = rtg_device_debug_package.pavo2_npy_save_node:main_41',
            'pavo2_npy_save_node_42 = rtg_device_debug_package.pavo2_npy_save_node:main_42',
            'pavo2_npy_save_node_43 = rtg_device_debug_package.pavo2_npy_save_node:main_43',
            'pavo2_npy_save_node_44 = rtg_device_debug_package.pavo2_npy_save_node:main_44',
            'pavo2_npy_save_node_45 = rtg_device_debug_package.pavo2_npy_save_node:main_45',
            'pcd_save_node_5 = rtg_device_debug_package.l5_pcd_save_node:main_5',
            'pcd_save_node_6 = rtg_device_debug_package.l5_pcd_save_node:main_6',
            'pcd_save_node_7 = rtg_device_debug_package.l5_pcd_save_node:main_7',
            'pcd_save_node_8 = rtg_device_debug_package.l5_pcd_save_node:main_8',
            'pcd_save_node_9 = rtg_device_debug_package.l5_pcd_save_node:main_9',
            'c3_image_saver_node = rtg_device_debug_package.c3_image_saver_node:main',
            'C15C16 = rtg_device_debug_package.C15C16:main',
            'gantry_data_collect_node = rtg_device_debug_package.gantry_data_collect_node:main',
            'c8c9_reconnect_test_node = rtg_device_debug_package.c8c9_reconnect_test_node:main',
        ],
    },
)
