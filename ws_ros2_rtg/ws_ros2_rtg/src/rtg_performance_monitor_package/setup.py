from glob import glob
import os
from setuptools import find_packages, setup

package_name = "rtg_performance_monitor_package"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="dnt",
    maintainer_email="xuyang@zhenjuetech.com",
    description="节点性能监控包",
    license="TODO: License declaration",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "algl_gantry_collision_area1_node = rtg_performance_monitor_package.gantry_collision.area1_main:main",
            "algl_gantry_collision_area2_node = rtg_performance_monitor_package.gantry_collision.area2_main:main",
            "algl_gantry_collision_area3_node = rtg_performance_monitor_package.gantry_collision.area3_main:main",
            "algl_gantry_collision_area4_node = rtg_performance_monitor_package.gantry_collision.area4_main:main",
            "algl_gantry_position_node = rtg_performance_monitor_package.gantry_position.main:main",
            "algl_person_detect_gantry_node = rtg_performance_monitor_package.person_detect.gantry_main:main",
            "algl_person_detect_spreader_node = rtg_performance_monitor_package.person_detect.spreader_main:main",
            "algl_board_smash_detect_node = rtg_performance_monitor_package.side_safety.board_smash_detect_main:main",
            "algl_side_safety_20ft_node = rtg_performance_monitor_package.side_safety.side_safe_20ft_main:main",
            "algl_side_safety_40ft_node = rtg_performance_monitor_package.side_safety.side_safe_40ft_main:main",
            "algl_stack_land_detect_node = rtg_performance_monitor_package.stack_land_detect.main:main",
            "algl_stack_scan_node = rtg_performance_monitor_package.stack_scan.main:main",
            "algl_truck_detect_node = rtg_performance_monitor_package.truck_detect.main:main",
            "algl_truck_detect_node_v1_1 = rtg_performance_monitor_package.truck_detect.main_v1_1:main",
            "algl_truck_ocr_node = rtg_performance_monitor_package.truck_ocr.main:main",
            "algl_truck_ocr_node_v1_1 = rtg_performance_monitor_package.truck_ocr.main_v1_1:main",
            "algl_spreader_collision_detect_node = rtg_performance_monitor_package.spreader_collision.main:main",
        ],
    },
)
