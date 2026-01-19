#!/usr/bin/env python3
"""
Complete launch file for YOLO-World with Pose 2D Visualizer

Launches:
- YOLO World detection node
- Pose transformer node  
- Pose 2D visualizer node

Usage:
    ros2 launch yolo_world_ros2 yolo_world_complete_launch.py color_image:=/your/camera/topic
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


DEFAULT_COLOR_TOPIC = '/arm_camera/color/image_raw'
DEFAULT_DEPTH_TOPIC = '/arm_camera/depth/image_rect_raw'
DEFAULT_DEPTH_INFO = '/arm_camera/depth/camera_info'
DEFAULT_COLOR_INFO = '/arm_camera/color/camera_info'


def generate_launch_description():
    ld = LaunchDescription()

    # Declare arguments
    declare_color_image = DeclareLaunchArgument(
        'color_image', 
        default_value=DEFAULT_COLOR_TOPIC,
        description='RGB camera topic'
    )
    declare_depth_image = DeclareLaunchArgument(
        'depth_image',
        default_value=DEFAULT_DEPTH_TOPIC,
        description='Depth image topic'
    )
    declare_depth_info = DeclareLaunchArgument(
        'depth_camerainfo',
        default_value=DEFAULT_DEPTH_INFO,
        description='Depth camera info topic'
    )
    declare_color_info = DeclareLaunchArgument(
        'color_camerainfo',
        default_value=DEFAULT_COLOR_INFO,
        description='RGB camera info topic'
    )

    ld.add_action(declare_color_image)
    ld.add_action(declare_depth_image)
    ld.add_action(declare_depth_info)
    ld.add_action(declare_color_info)

    # YOLO World detection node
    node_yolo_world_ros2 = Node(
        package='yolo_world_ros2',
        executable='yolo_world_ros2',
        output='screen',
        remappings=[
            ('color_image_raw', LaunchConfiguration('color_image'))
        ],
    )

    # Pose transformer node
    node_pose_transformer = Node(
        package='yolo_world_ros2',
        executable='pose_transformer',
        output='screen',
        remappings=[
            ('depth_image_raw', LaunchConfiguration('depth_image')),
            ('depth_camerainfo', LaunchConfiguration('depth_camerainfo')),
            ('color_camerainfo', LaunchConfiguration('color_camerainfo'))
        ],
    )

    # Pose 2D Visualizer node
    node_pose_visualizer = Node(
        package='yolo_world_ros2',
        executable='pose_visualizer',
        output='screen',
    )

    ld.add_action(node_yolo_world_ros2)
    ld.add_action(node_pose_transformer)
    ld.add_action(node_pose_visualizer)

    return ld
