from setuptools import find_packages, setup

package_name = 'algl_person_detect_package'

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
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'C22_TEST = algl_person_detect_package.run_gantry_detect_test:main',
            'algl_person_detect_gantry_node = algl_person_detect_package.run_gantry_detect:main',
            'algl_person_detect_spreader_node = algl_person_detect_package.run_spreader_detect_v1_1:main',
            'algl_person_detect_gantry_node_v2 = algl_person_detect_package.main:main_gantry_v2',
            'algl_person_detect_spreader_node_v2 = algl_person_detect_package.main:main_spreader_v2',
        ],
    },
)
