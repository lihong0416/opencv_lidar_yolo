from setuptools import find_packages, setup

package_name = 'algl_side_safety_package'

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
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='侧面安全相关检测',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 'algl_side_safety_node = algl_side_safety_package.main:main',
            'algl_side_safety_node_v2 = algl_side_safety_package.main:main_v2',
            'pointcloud_smash_detect_node = algl_side_safety_package.pointcloud_smash_detect_node:main',
            'board_smash_detect_node = algl_side_safety_package.board_smash_detect_node:main',
            'side_40ft_detect_node = algl_side_safety_package.side_safe_40ft_node_v1_2:main',
            'side_20ft_detect_node = algl_side_safety_package.side_safe_20ft_node_v1_2:main',
        ],
    },
)
