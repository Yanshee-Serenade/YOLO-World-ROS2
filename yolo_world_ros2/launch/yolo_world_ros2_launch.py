#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


DEFAULT_COLOR_TOPIC = '/camera/image_raw'
DEFAULT_DEPTH_TOPIC = '/depth_anything_3/depth'
DEFAULT_COLOR_INFO = '/camera/camera_info'
DEFAULT_DEPTH_SCALE = 20.0
DEFAULT_DEPTH_BEGIN = 1.0
DEFAULT_DOWNSCALE_FACTOR = 4


def generate_launch_description():

    ld = LaunchDescription()

    declare_color_image = DeclareLaunchArgument(
        'color_image', 
        default_value=DEFAULT_COLOR_TOPIC,
        description='Color image topic'
    )
    declare_depth_image = DeclareLaunchArgument(
        'depth_image',
        default_value=DEFAULT_DEPTH_TOPIC,
        description='Depth image topic'
    )
    
    declare_color_info = DeclareLaunchArgument(
        'color_camerainfo',
        default_value=DEFAULT_COLOR_INFO,
        description='Color camera info topic'
    )
    
    declare_depth_scale = DeclareLaunchArgument(
        'depth_scale',
        default_value=str(DEFAULT_DEPTH_SCALE),
        description='Depth scale multiplier for point cloud generation'
    )
    
    declare_depth_begin = DeclareLaunchArgument(
        'depth_begin',
        default_value=str(DEFAULT_DEPTH_BEGIN),
        description='Depth offset for point cloud generation'
    )
    
    declare_downscale_factor = DeclareLaunchArgument(
        'downscale_factor',
        default_value=str(DEFAULT_DOWNSCALE_FACTOR),
        description='Downscale factor for point cloud generation'
    )
    
    ld.add_action(declare_color_image)
    ld.add_action(declare_depth_image)
    ld.add_action(declare_color_info)
    ld.add_action(declare_depth_scale)
    ld.add_action(declare_depth_begin)
    ld.add_action(declare_downscale_factor)

    node_yolo_world_ros2 = Node(
        package='yolo_world_ros2',
        executable='yolo_world_ros2',
        remappings=[
            ('color_image_raw', LaunchConfiguration('color_image'))
        ],
    )

    node_pose_transformer = Node(
        package='yolo_world_ros2',
        executable='pose_transformer',
        remappings=[
            ('depth_image_raw', LaunchConfiguration('depth_image')),
            ('color_camerainfo', LaunchConfiguration('color_camerainfo'))
        ],
        parameters=[
            {'depth_scale': LaunchConfiguration('depth_scale')},
            {'depth_begin': LaunchConfiguration('depth_begin')}
        ]
    )

    node_pointcloud_generator = Node(
        package='yolo_world_ros2',
        executable='pointcloud_generator',
        remappings=[
            ('color_topic', LaunchConfiguration('color_image')),
            ('depth_topic', LaunchConfiguration('depth_image')),
            ('info_topic', LaunchConfiguration('color_camerainfo'))
        ],
        parameters=[
            {'depth_scale': LaunchConfiguration('depth_scale')},
            {'depth_begin': LaunchConfiguration('depth_begin')},
            {'downsample_factor': LaunchConfiguration('downscale_factor')}
        ]
    )

    ld.add_action(node_yolo_world_ros2)
    ld.add_action(node_pose_transformer)
    ld.add_action(node_pointcloud_generator)


    return ld
