#!/usr/bin/env python3
"""
Pose 2D Visualizer - Displays color image with pose detections overlaid.

This utility subscribes to:
- /color_image_raw: Raw color image from camera
- /yolo_world/pose/pose_2d: Detected object poses with class names

Displays the color image with:
- Circle markers at the center point (x, y)
- Class name text labels next to each detection
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from sensor_msgs.msg import Image
from yolo_world_interfaces.msg import RoiPoseArray
from cv_bridge import CvBridge
import cv2
import numpy as np
from collections import deque
from threading import Lock


class Pose2DVisualizer(Node):
    def __init__(self):
        super().__init__('pose_2d_visualizer')
        
        # Parameters
        self.declare_parameter('window_name', 'YOLO-World Pose 2D Visualization')
        self.declare_parameter('marker_radius', 5)
        self.declare_parameter('marker_color', [0, 255, 0])  # BGR: Green
        self.declare_parameter('marker_thickness', 2)
        self.declare_parameter('text_color', [0, 255, 0])  # BGR: Green
        self.declare_parameter('text_font_scale', 0.6)
        self.declare_parameter('text_thickness', 2)
        self.declare_parameter('text_offset_x', 10)
        self.declare_parameter('text_offset_y', -5)
        
        self.window_name = self.get_parameter('window_name').value
        self.marker_radius = self.get_parameter('marker_radius').value
        self.marker_color = tuple(self.get_parameter('marker_color').value)
        self.marker_thickness = self.get_parameter('marker_thickness').value
        self.text_color = tuple(self.get_parameter('text_color').value)
        self.text_font_scale = self.get_parameter('text_font_scale').value
        self.text_thickness = self.get_parameter('text_thickness').value
        self.text_offset_x = self.get_parameter('text_offset_x').value
        self.text_offset_y = self.get_parameter('text_offset_y').value
        
        # OpenCV bridge
        self.bridge = CvBridge()
        
        # QoS
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10
        )
        
        # Storage for latest data
        self.latest_image = None
        self.latest_poses = None
        self.data_lock = Lock()
        
        # Subscriptions
        self.image_subscription = self.create_subscription(
            Image,
            '/color_image_raw',
            self.image_callback,
            qos_profile
        )
        
        self.pose_subscription = self.create_subscription(
            RoiPoseArray,
            '/yolo_world/pose/pose_2d',
            self.pose_callback,
            qos_profile
        )
        
        # Create window
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        
        # Timer for visualization update
        self.create_timer(0.033, self.visualization_loop)  # ~30 Hz
        
        self.get_logger().info(f"Pose 2D Visualizer initialized")
        self.get_logger().info(f"  - Image topic: /color_image_raw")
        self.get_logger().info(f"  - Pose topic: /yolo_world/pose/pose_2d")
        self.get_logger().info(f"  - Window: {self.window_name}")

    def image_callback(self, msg: Image):
        """Callback for receiving color images."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            with self.data_lock:
                self.latest_image = cv_image.copy()
        except Exception as e:
            self.get_logger().error(f"Error converting image: {str(e)}")

    def pose_callback(self, msg: RoiPoseArray):
        """Callback for receiving pose detections."""
        with self.data_lock:
            self.latest_poses = msg

    def visualization_loop(self):
        """Main visualization loop."""
        with self.data_lock:
            if self.latest_image is None:
                return
            
            image = self.latest_image.copy()
            poses = self.latest_poses
        
        # Draw poses on image
        if poses is not None and len(poses.poses) > 0:
            image = self.draw_poses(image, poses)
        
        # Display
        cv2.imshow(self.window_name, image)
        cv2.waitKey(1)

    def draw_poses(self, image: np.ndarray, poses: RoiPoseArray) -> np.ndarray:
        """
        Draw pose markers and labels on image.
        
        Args:
            image: Input image
            poses: RoiPoseArray message containing detections
            
        Returns:
            Image with poses drawn
        """
        display_image = image.copy()
        
        for pose in poses.poses:
            x = pose.x
            y = pose.y
            class_name = pose.class_name
            conf = pose.conf
            
            # Draw circle at center point
            cv2.circle(
                display_image,
                (x, y),
                self.marker_radius,
                self.marker_color,
                self.marker_thickness
            )
            
            # Draw crosshair
            line_length = self.marker_radius + 5
            cv2.line(
                display_image,
                (x - line_length, y),
                (x + line_length, y),
                self.marker_color,
                1
            )
            cv2.line(
                display_image,
                (x, y - line_length),
                (x, y + line_length),
                self.marker_color,
                1
            )
            
            # Draw text label with class name and confidence
            text = f"{class_name} ({conf:.2f})"
            text_x = x + self.text_offset_x
            text_y = y + self.text_offset_y
            
            # Get text size for background
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_width, text_height), baseline = cv2.getTextSize(
                text,
                font,
                self.text_font_scale,
                self.text_thickness
            )
            
            # Draw background rectangle for text
            cv2.rectangle(
                display_image,
                (text_x - 2, text_y - text_height - 2),
                (text_x + text_width + 2, text_y + baseline + 2),
                (0, 0, 0),  # Black background
                -1  # Filled
            )
            
            # Draw text
            cv2.putText(
                display_image,
                text,
                (text_x, text_y),
                font,
                self.text_font_scale,
                self.text_color,
                self.text_thickness
            )
        
        return display_image

    def __del__(self):
        """Cleanup on destruction."""
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = Pose2DVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
