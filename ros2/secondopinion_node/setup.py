from setuptools import setup

package_name = "secondopinion_node"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    description="Camera-LiDAR trust map for off-road driving",
    license="MIT",
    entry_points={"console_scripts": ["secondopinion_node = secondopinion_node.node:main"]},
)
