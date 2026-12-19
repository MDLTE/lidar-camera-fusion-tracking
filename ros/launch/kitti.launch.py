"""Play a KITTI sequence, track its objects and show them in RViz."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    arguments = {"root": "/data/kitti", "sequence": "0001", "rate": "10.0", "loop": "true",
                 "model": "/ws/models/yolov8m.onnx", "use_gpu": "true", "rviz": "true"}

    def value(name, kind=str):
        return ParameterValue(LaunchConfiguration(name), value_type=kind)

    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in arguments.items()] + [
            Node(package="lcf_ros", executable="kitti_player", output="screen",
                 parameters=[{"root": value("root"), "sequence": value("sequence"),
                              "rate": value("rate", float), "loop": value("loop", bool)}]),
            Node(package="lcf_ros", executable="fusion_node", output="screen",
                 parameters=[{"model": value("model"), "use_gpu": value("use_gpu", bool)}]),
            Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")),
                 arguments=["-d", PathJoinSubstitution(
                     [FindPackageShare("lcf_ros"), "rviz", "fusion.rviz"])]),
        ])
