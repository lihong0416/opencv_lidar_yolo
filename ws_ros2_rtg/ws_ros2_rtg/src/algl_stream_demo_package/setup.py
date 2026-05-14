from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'algl_stream_demo_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='dnt',
    maintainer_email='xuyang@zhenjuetech.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'unified_infer_client_demo_node = algl_stream_demo_package.unified_infer_client_demo_node:main',
            'algl_stream_demo_node1 = algl_stream_demo_package.algl_stream_demo_node:main',
            'algl_stream_demo_node2 = algl_stream_demo_package.algl_stream_demo_node:main2',
            'algl_stream_demo_node3 = algl_stream_demo_package.algl_stream_demo_node:main3',
        ],
    },
)
