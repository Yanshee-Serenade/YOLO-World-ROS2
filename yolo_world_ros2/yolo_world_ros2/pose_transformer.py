#!/usr/bin/env python3
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from rclpy.node import Node
import rclpy

from message_filters import ApproximateTimeSynchronizer, Subscriber
# Updated import for new custom message
from yolo_world_interfaces.msg import Object2DArray
from sensor_msgs.msg import Image, CameraInfo
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA

from cv_bridge import CvBridge
import numpy as np
import cv2
import random


class PoseTransformer(Node):
    def __init__(self):
        super().__init__('pose_transformer')
        
        # Parameters
        self.declare_parameter('depth_scale', 20)
        self.declare_parameter('depth_begin', 1.0)
        self.declare_parameter('marker_lifetime', 0.5) 
        self.declare_parameter('depth_sample_size', 5)

        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10
        )
        
        # Subscribers
        pose_sub = Subscriber(self, Object2DArray, '/yolo_world/targets_2d')
        depth_sub = Subscriber(self, Image, '/depth_image_raw')
        # Removed depth_info_sub
        color_info_sub = Subscriber(self, CameraInfo, '/color_camerainfo')
        
        # Time Synchronizer (Reduced to 3 inputs)
        self.ts = ApproximateTimeSynchronizer(
            [pose_sub, depth_sub, color_info_sub],
            queue_size=100,
            slop=0.1
        )
        self.ts.registerCallback(self.sync_callback)

        # Publishers (Removed PoseStampedArray publisher)
        self.marker_pub = self.create_publisher(MarkerArray, '/yolo_world/markers', 10)
        
        # Initialization
        self.bridge = CvBridge()
        self.color_camera_matrix = None
        
        # Helper for persistent colors based on Track ID
        self.id_colors = {}
        self.last_marker_ids = set()

    def sync_callback(self, obj_array_msg, depth_msg, color_info_msg):
        try:
            # Initialize Camera Parameters once
            if self.color_camera_matrix is None:
                self.color_camera_matrix = np.array(color_info_msg.k).reshape(3, 3)
                self.get_logger().info("Color Camera parameters initialized")
            
            # Convert Depth Image
            depth_image_raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
            
            # Resize Depth Image to match Color Camera Resolution
            # We assume the 2D bounding boxes are in the Color Camera Frame.
            # To sample depth correctly, we scale the depth map to the color map size.
            target_height = color_info_msg.height
            target_width = color_info_msg.width
            
            if target_height > 0 and target_width > 0:
                # Use NEAREST interpolation to avoid creating fake depth values at edges
                depth_image = cv2.resize(
                    depth_image_raw, 
                    (target_width, target_height), 
                    interpolation=cv2.INTER_NEAREST
                )
            else:
                # Fallback if camera info is empty (unlikely)
                depth_image = depth_image_raw

            depth_scale = self.get_parameter('depth_scale').value
            depth_begin = self.get_parameter('depth_begin').value
            sample_size = self.get_parameter('depth_sample_size').value
            
            marker_array = MarkerArray()
            current_marker_ids = set()
            
            # Cleanup old markers
            for m_id in self.last_marker_ids:
                marker = Marker()
                marker.header = obj_array_msg.header
                marker.id = m_id
                marker.action = Marker.DELETE
                marker_array.markers.append(marker)
            
            # Process detected objects
            for obj in obj_array_msg.objects:
                
                # Since we resized the depth map, u and v are identical 
                # to the 2D detection center
                u = int(obj.x_center)
                v = int(obj.y_center)
                
                # Get Median Depth at center point
                depth = self._get_median_depth(
                    depth_image, 
                    u, 
                    v, 
                    sample_size
                ) * depth_scale + depth_begin
                
                # Skip invalid depth
                if depth <= 0:
                    continue
                
                # Calculate 3D Coordinates (Pinhole Model)
                # We use the COLOR camera matrix now, because u,v are in color frame
                # and depth has been scaled to match.
                fx = self.color_camera_matrix[0, 0]
                fy = self.color_camera_matrix[1, 1]
                cx = self.color_camera_matrix[0, 2]
                cy = self.color_camera_matrix[1, 2]

                x = (u - cx) * depth / fx
                y = (v - cy) * depth / fy
                z = depth
                
                # ID Handling
                if obj.tracking_id != -1:
                    instance_id_str = f"{obj.class_name}_{obj.tracking_id}"
                    numeric_id = obj.tracking_id
                else:
                    instance_id_str = f"{obj.class_name}_undetected"
                    numeric_id = random.randint(1000, 9999)

                # 1. Sphere Marker
                color = self._get_color_by_id(numeric_id)
                marker_id_sphere = numeric_id * 2
                
                marker = Marker()
                marker.header = obj_array_msg.header
                marker.ns = "spheres"
                marker.id = marker_id_sphere
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.lifetime = rclpy.duration.Duration(
                    seconds=self.get_parameter('marker_lifetime').value).to_msg()
                marker.pose.position = Point(x=x, y=y, z=z)
                marker.scale.x = 0.1
                marker.scale.y = 0.1
                marker.scale.z = 0.1
                marker.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=1.0)
                marker_array.markers.append(marker)
                current_marker_ids.add(marker_id_sphere)
                
                # 2. Text Marker
                marker_id_text = marker_id_sphere + 1
                text_marker = Marker()
                text_marker.header = obj_array_msg.header
                text_marker.ns = "texts"
                text_marker.id = marker_id_text
                text_marker.type = Marker.TEXT_VIEW_FACING
                text_marker.action = Marker.ADD
                text_marker.lifetime = rclpy.duration.Duration(
                    seconds=self.get_parameter('marker_lifetime').value).to_msg()
                text_marker.pose.position = Point(x=x, y=y, z=z+0.15)
                text_marker.scale.z = 0.1
                text_marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
                text_marker.text = f"{instance_id_str}\nconf: {obj.conf:.2f}"
                marker_array.markers.append(text_marker)
                current_marker_ids.add(marker_id_text)

            # Update state
            self.last_marker_ids = current_marker_ids
            
            # Publish
            if marker_array.markers:
                self.marker_pub.publish(marker_array)

        except Exception as e:
            self.get_logger().error(f"Processing error: {str(e)}")

    def _get_median_depth(self, depth_image, u, v, size):
        """Calculate median depth around a pixel to reduce noise"""
        h, w = depth_image.shape
        half = size // 2
        
        # Boundary checks
        if u < 0 or u >= w or v < 0 or v >= h:
            return 0.0

        u_min = max(0, u-half)
        u_max = min(w, u+half+1)
        v_min = max(0, v-half)
        v_max = min(h, v+half+1)
        
        roi = depth_image[v_min:v_max, u_min:u_max]
        valid_depths = roi[roi > 0]
        
        return float(np.median(valid_depths)) if valid_depths.size > 0 else 0.0

    def _get_color_by_id(self, tracking_id):
        """Generate a consistent color for a specific tracking ID"""
        if tracking_id not in self.id_colors:
            self.id_colors[tracking_id] = (
                random.uniform(0.2, 1.0),
                random.uniform(0.2, 1.0),
                random.uniform(0.2, 1.0)
            )
        return self.id_colors[tracking_id]


def main(args=None):
    rclpy.init(args=args)
    node = PoseTransformer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()