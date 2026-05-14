from setuptools import find_packages, setup

package_name = "rtg_common_package"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "rtg_dao_package", "py_common_package", "pyzmq"],
    zip_safe=True,
    maintainer="xy",
    maintainer_email="xuyang@zhenjue.tech",
    description="RTG通用工具库",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [],
    },
)
