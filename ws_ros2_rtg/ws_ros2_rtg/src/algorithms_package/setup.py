from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'algorithms_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    include_package_data=True,
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'weights'), glob('algorithms_package/weights/*.pt')),
        (os.path.join('share', package_name, 'weights'), glob('algorithms_package/weights/*.pth')),
        (os.path.join('share', package_name, 'weights'), glob('algorithms_package/weights/*.onnx')),
        (os.path.join('share', package_name, 'configs'), glob('algorithms_package/configs/*.yml')),
        (os.path.join('share', package_name, 'configs'), glob('algorithms_package/configs/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='复用算法',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)
