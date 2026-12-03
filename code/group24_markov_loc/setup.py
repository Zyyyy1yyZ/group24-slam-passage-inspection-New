from glob import glob

from setuptools import setup

package_name = "group24_markov_loc"

setup(
    name=package_name,
    version="0.5.3",
    packages=["markov_loc"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Zikun Yang",
    description="Discrete Markov localisation with uncertainty outputs (Group 24, Member 2)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["markov_localiser = markov_loc.ros_node:main"]},
)
