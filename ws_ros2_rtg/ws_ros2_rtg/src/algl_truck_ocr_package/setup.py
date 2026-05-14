from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'algl_truck_ocr_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'weights'), glob('algl_truck_ocr_package/weights/*.pt'))
    ],
    install_requires=['setuptools',
                      'rtg_dao_package'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='huangjiakang@zhenjuetech.com',
    description='集卡信息识别节点',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'algl_truck_ocr_node = algl_truck_ocr_package.main:main',
            'algl_truck_ocr_node_v1.1 = algl_truck_ocr_package.run_truck_ocr:main',
            'video_test = algl_truck_ocr_package.test.run_truck_ocr_test:main'
        ],
    },
)
