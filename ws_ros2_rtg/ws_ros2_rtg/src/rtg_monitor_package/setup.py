from setuptools import find_packages, setup

package_name = 'rtg_monitor_package'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/templates', ['rtg_monitor_package/templates/monitor_panel.html']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='xy',
    maintainer_email='xuyang@zhenjue.tech',
    description='RTG系统监控包，包含系统资源监控和定时任务功能',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'scheduled_task_node = rtg_monitor_package.scheduled_task_node:main',
            'web_monitor_panel = rtg_monitor_package.web_monitor_panel:main',
        ],
    },
)
