import os
from glob import glob
from setuptools import find_packages, setup

package_name = "rtg_dao_package"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=[
        "py_common_package",
        "dynaconf",
        "psycopg2",
        "sqlalchemy",
    ],
    zip_safe=True,
    maintainer="xy",
    maintainer_email="xuyang@zhenjue.tech",
    description="RTG数据访问层",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [],
    },
)
