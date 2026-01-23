#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
import message_filters
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from cv_bridge import CvBridge
import cv2
import numpy as np
import struct

class ImageToPointCloud(Node):
    def __init__(self):
        super().__init__('img_to_pcl')

        # Parameters
        self.declare_parameter('downsample_factor', 4) # Downsample by 4x as requested
        self.declare_parameter('depth_scale', 20.0)
        self.declare_parameter('depth_begin', 1.0)

        # QoS for Sensor Data (Best Effort is standard for images)
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10
        )

        # Topics (Hardcoded as requested)
        color_topic = '/camera/image_slow'
        depth_topic = '/depth_anything_3/depth'
        info_topic = '/camera/camera_info'

        self.get_logger().info(f"Subscribing to: {color_topic}, {depth_topic}")

        # Subscribers
        self.sub_color = message_filters.Subscriber(self, Image, color_topic, qos_profile=qos_profile)
        self.sub_depth = message_filters.Subscriber(self, Image, depth_topic, qos_profile=qos_profile)
        self.sub_info = message_filters.Subscriber(self, CameraInfo, info_topic, qos_profile=qos_profile)

        # Synchronizer
        # queue_size=10, slop=0.2 seconds tolerance for sync
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.sub_color, self.sub_depth, self.sub_info], 
            queue_size=10, 
            slop=0.2
        )
        self.ts.registerCallback(self.sync_callback)

        # Publisher
        self.pcl_pub = self.create_publisher(PointCloud2, '/point_cloud', 10)

        self.bridge = CvBridge()

    def sync_callback(self, color_msg, depth_msg, info_msg):
        try:
            factor = self.get_parameter('downsample_factor').value
            depth_multiplier = self.get_parameter('depth_scale').value
            depth_begin = self.get_parameter('depth_begin').value

            # 1. Convert Images
            # Color: Convert to RGB (OpenCV uses BGR by default)
            cv_color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
            cv_color = cv2.cvtColor(cv_color, cv2.COLOR_BGR2RGB)
            
            # Depth: Convert to float32
            cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')

            # 2. Resize Logic
            # Target dimensions based on Color image downsampling
            target_h = cv_color.shape[0] // factor
            target_w = cv_color.shape[1] // factor
            
            # Resize Color
            cv_color_resized = cv2.resize(cv_color, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            
            # Resize Depth to match the Color dimensions exactly
            cv_depth_resized = cv2.resize(cv_depth, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

            # 3. Apply Depth Scaling (from reference)
            # The reference used `depth * 20`. 
            # Note: Ensure units are meters for RViz. If 20 makes it meters, great. 
            # If 20 is arbitrary scaling, the cloud will look stretched.
            z_m = cv_depth_resized * depth_multiplier + depth_begin

            # 4. Handle Intrinsics
            # We must scale the intrinsics because we downsampled the resolution
            K = np.array(info_msg.k).reshape(3, 3)
            fx = K[0, 0] / factor
            fy = K[1, 1] / factor
            cx = K[0, 2] / factor
            cy = K[1, 2] / factor

            # 5. Vectorized Point Cloud Generation (Pure Numpy)
            
            # Generate grid of coordinates (u, v)
            # u is x-axis (columns), v is y-axis (rows)
            u_indices = np.arange(target_w)
            v_indices = np.arange(target_h)
            u_grid, v_grid = np.meshgrid(u_indices, v_indices) # Shape (H, W)

            # Pinhole Camera Model
            # x = (u - cx) * z / fx
            # y = (v - cy) * z / fy
            x_m = (u_grid - cx) * z_m / fx
            y_m = (v_grid - cy) * z_m / fy

            # 6. Pack Color Data for PointCloud2 (float32 masquerading as packed uint32)
            # Structure: 0x00RRGGBB (little endian usually)
            # Cast to uint32 to allow bit shifting
            r = cv_color_resized[:, :, 0].astype(np.uint32)
            g = cv_color_resized[:, :, 1].astype(np.uint32)
            b = cv_color_resized[:, :, 2].astype(np.uint32)
            
            # Pack: (R << 16) | (G << 8) | B
            rgb_packed = (r << 16) | (g << 8) | b
            # View as float32 to match PointCloud2 standard
            rgb_f32 = rgb_packed.view(np.float32)

            # 7. Flatten and Filter
            # Stack into (N, 4) array: [x, y, z, rgb]
            # Flatten arrays
            points = np.stack([x_m.ravel(), y_m.ravel(), z_m.ravel(), rgb_f32.ravel()], axis=1)

            # Filter out invalid points (z <= 0 or NaNs) to keep RViz clean
            valid_mask = (points[:, 2] > 0) & np.isfinite(points[:, 2])
            points = points[valid_mask]

            # 8. Create PointCloud2 Message
            pcl_msg = self.create_pointcloud2(points, color_msg.header)
            self.pcl_pub.publish(pcl_msg)

        except Exception as e:
            self.get_logger().error(f"Error processing PCL: {e}")

    def create_pointcloud2(self, points_data, header):
        """
        Creates a PointCloud2 message from numpy array [N, 4] (x, y, z, rgb)
        """
        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width = points_data.shape[0]
        
        # Fields: x, y, z, rgb
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        
        msg.is_bigendian = False
        msg.point_step = 16 # 4 fields * 4 bytes
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True # We filtered invalids already
        msg.data = points_data.astype(np.float32).tobytes()
        
        return msg

def main(args=None):
    rclpy.init(args=args)
    node = ImageToPointCloud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()