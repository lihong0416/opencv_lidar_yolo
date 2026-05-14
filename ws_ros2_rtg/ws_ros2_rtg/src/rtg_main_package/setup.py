from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rtg_main_package'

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
    description='RTG主节点',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'rtg_main_node = rtg_main_package.main:main',
            'rtg_ct_node = rtg_main_package.run_ct:main',
            'rtg_vi_node = rtg_main_package.run_vi:main',
        ],
    },
)
