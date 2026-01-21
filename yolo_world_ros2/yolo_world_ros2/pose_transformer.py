#!/usr/bin/env python3
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from rclpy.node import Node
import rclpy

from message_filters import ApproximateTimeSynchronizer, Subscriber
# Updated import for new custom message
from yolo_world_interfaces.msg import Object2DArray, PoseStampedArray
from sensor_msgs.msg import Image, CameraInfo
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, PoseStamped
from std_msgs.msg import ColorRGBA

from cv_bridge import CvBridge
import numpy as np
import random


class PoseTransformer(Node):
    def __init__(self):
        super().__init__('pose_transformer')
        
        # Parameters
        self.declare_parameter('depth_scale', 1)
        self.declare_parameter('marker_lifetime', 0.5) # Increased slightly for stability
        self.declare_parameter('depth_sample_size', 5)

        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10
        )
        
        # Subscribers
        # Listen to the new Object2DArray from the YOLO node
        pose_sub = Subscriber(self, Object2DArray, '/yolo_world/targets_2d')
        depth_sub = Subscriber(self, Image, '/depth_image_raw')
        depth_info_sub = Subscriber(self, CameraInfo, '/depth_camerainfo')
        color_info_sub = Subscriber(self, CameraInfo, '/color_camerainfo')
        
        # Time Synchronizer
        self.ts = ApproximateTimeSynchronizer(
            [pose_sub, depth_sub, depth_info_sub, color_info_sub],
            queue_size=100,
            slop=0.1
        )
        self.ts.registerCallback(self.sync_callback)

        # 1. Initialize a tracker dict
        self.latest_times = {
            'yolo': 0.0,
            'depth': 0.0,
            'd_info': 0.0,
            'c_info': 0.0
        }

        # 2. Define a helper to print status
        def monitor(name, msg):
            # Calculate seconds
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.latest_times[name] = t

            # Print the "Race" status
            # This lets you see if one topic is "stuck" in the past
            self.get_logger().info(
                f"LATEST SEEN | "
                f"Yolo: {self.latest_times['yolo']:.3f} | "
                f"Depth: {self.latest_times['depth']:.3f} | "
                f"D_Info: {self.latest_times['d_info']:.3f} | "
                f"C_Info: {self.latest_times['c_info']:.3f}"
            )

        # 3. Register these "spies" directly to the subscribers
        # (Do this BEFORE passing them to ApproximateTimeSynchronizer)
        pose_sub.registerCallback(lambda m: monitor('yolo', m))
        depth_sub.registerCallback(lambda m: monitor('depth', m))
        depth_info_sub.registerCallback(lambda m: monitor('d_info', m))
        color_info_sub.registerCallback(lambda m: monitor('c_info', m))
        
        # Publishers
        self.marker_pub = self.create_publisher(MarkerArray, '/yolo_world/markers', 10)
        self.pose_pub = self.create_publisher(PoseStampedArray, '/yolo_world/pose/pose_3d', 10)
        
        # Initialization
        self.bridge = CvBridge()
        self.depth_camera_matrix = None
        self.color_camera_matrix = None
        self.depth_dist_coeffs = None
        self.color_dist_coeffs = None
        
        # Helper for persistent colors based on Track ID
        self.id_colors = {}
        self.last_marker_ids = set()

    def sync_callback(self, obj_array_msg, depth_msg, depth_info_msg, color_info_msg):
        try:
            # Initialize Camera Parameters once
            if self.depth_camera_matrix is None or self.color_camera_matrix is None:
                self.depth_camera_matrix = np.array(depth_info_msg.k).reshape(3, 3)
                self.color_camera_matrix = np.array(color_info_msg.k).reshape(3, 3)
                self.depth_dist_coeffs = np.array(depth_info_msg.d)
                self.color_dist_coeffs = np.array(color_info_msg.d)
                self.get_logger().info("Camera parameters initialized")
            
            # Convert Depth Image
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
            depth_scale = self.get_parameter('depth_scale').value
            sample_size = self.get_parameter('depth_sample_size').value
            
            marker_array = MarkerArray()
            current_marker_ids = set()
            pose_stamped_list = []
            
            # Cleanup old markers
            for m_id in self.last_marker_ids:
                marker = Marker()
                marker.header = obj_array_msg.header
                marker.id = m_id
                marker.action = Marker.DELETE
                marker_array.markers.append(marker)
            
            # Process detected objects
            for obj in obj_array_msg.objects:
                
                # Align Color coordinates (2D center) to Depth coordinates
                u_depth, v_depth = self._align_color_to_depth(
                    obj.x_center, obj.y_center,
                    self.color_camera_matrix,
                    self.depth_camera_matrix
                )
                
                # Get Median Depth at center point
                depth = self._get_median_depth(
                    depth_image, 
                    int(u_depth), 
                    int(v_depth), 
                    sample_size
                ) * depth_scale
                
                # Skip invalid depth
                if depth <= 0:
                    self.get_logger().info(f"Got depth {depth} <= 0, discard")
                    continue
                
                # Calculate 3D Coordinates (Pinhole Model)
                x = (u_depth - self.depth_camera_matrix[0, 2]) * depth / self.depth_camera_matrix[0, 0]
                y = (v_depth - self.depth_camera_matrix[1, 2]) * depth / self.depth_camera_matrix[1, 1]
                z = depth
                
                # Use the Tracking ID from 2D YOLO directly
                # If Tracking ID is -1 (lost or not enabled), create a temporary one (though less stable)
                if obj.tracking_id != -1:
                    instance_id_str = f"{obj.class_name}_{obj.tracking_id}"
                    numeric_id = obj.tracking_id
                else:
                    instance_id_str = f"{obj.class_name}_undetected"
                    numeric_id = random.randint(1000, 9999) # Fallback

                # 1. Sphere Marker
                color = self._get_color_by_id(numeric_id)
                marker_id_sphere = numeric_id * 2  # Simple hash for unique marker ID
                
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
                
                # 3. Create PoseStamped (Center of the 2D box in 3D space)
                ps = PoseStamped()
                ps.header = depth_msg.header # Use depth timestamp for sync validity
                ps.header.frame_id = obj_array_msg.header.frame_id # Keep original frame
                # Optional: Use class name as frame_id if you want tf transforms, 
                # but usually we keep camera frame and just publish the point.
                
                ps.pose.position.x = x
                ps.pose.position.y = y
                ps.pose.position.z = z
                ps.pose.orientation.w = 1.0 # Identity quaternion
                pose_stamped_list.append(ps)

            # Update state
            self.last_marker_ids = current_marker_ids
            
            # Publish
            if marker_array.markers:
                self.get_logger().info(f"Published markers ({len(marker_array.markers)})")
                self.marker_pub.publish(marker_array)
            
            if pose_stamped_list:
                pose_array_msg = PoseStampedArray()
                pose_array_msg.header = depth_msg.header
                pose_array_msg.posestampedarray = pose_stamped_list
                self.get_logger().info(f"Published pose ({len(pose_stamped_list)})")
                self.pose_pub.publish(pose_array_msg)

        except Exception as e:
            self.get_logger().error(f"Processing error: {str(e)}")

    def _align_color_to_depth(self, u_color, v_color, color_matrix, depth_matrix):
        """Map coordinates from Color camera frame to Depth camera frame"""
        scale_x = depth_matrix[0, 0] / color_matrix[0, 0]
        scale_y = depth_matrix[1, 1] / color_matrix[1, 1]
        u_depth = (u_color - color_matrix[0, 2]) * scale_x + depth_matrix[0, 2]
        v_depth = (v_color - color_matrix[1, 2]) * scale_y + depth_matrix[1, 2]
        return u_depth, v_depth

    def _get_median_depth(self, depth_image, u, v, size):
        """Calculate median depth around a pixel to reduce noise"""
        h, w = depth_image.shape
        half = size // 2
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
            # Use Random with a seed based on ID for consistency if restarted, 
            # or just random.uniform is fine if map is kept.
            # Here we just generate a random color and cache it.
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