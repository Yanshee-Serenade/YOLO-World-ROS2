#!/usr/bin/env python3
import time
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from rclpy.node import Node
import rclpy

# Import new custom messages
from yolo_world_interfaces.msg import Object2DArray, Object2D
from yolo_world_interfaces.srv import SetClasses
from sensor_msgs.msg import Image
from std_srvs.srv import SetBool

from cv_bridge import CvBridge
import cv2
import numpy as np

from ultralytics import YOLO


class YoloWorldRos2(Node):
    def __init__(self):
        super().__init__('yolo_world_ros2')

        # Parameters
        self.declare_parameter('yolo_model', 'yolov8l-world.pt')
        self.declare_parameter('device', 'cuda') # 'cuda' or 'cpu'
        self.declare_parameter('publish_image', True)
        self.declare_parameter('target_hz', 10.0)
        self.declare_parameter('queue_size', 1)

        self.yolo_model_path = self.get_parameter('yolo_model').get_parameter_value().string_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        self.publish_debug_image = self.get_parameter('publish_image').get_parameter_value().bool_value
        self.target_hz = self.get_parameter('target_hz').get_parameter_value().double_value
        self.queue_size = self.get_parameter('queue_size').get_parameter_value().integer_value
        
        self.detect_conf = 0.1
        self.execute = True # Always start execution by default
        
        # Rate limiting
        self.min_frame_interval = 1.0 / self.target_hz - 0.01
        self.last_process_time = 0.0

        # Initialize YOLO-World model
        self.model = self.bringup_model()
        
        # OpenCV Bridge
        self.bridge = CvBridge()

        # Subscribers
        self.subscription = self.create_subscription(
            Image,
            '/color_image_raw',
            self.image_callback,
            self.queue_size
        )
        
        # Publishers
        self.publisher_ = self.create_publisher(
            Object2DArray,
            '/yolo_world/targets_2d',
            self.queue_size
        )

        self.image_pub_ = self.create_publisher(
            Image,
            '/yolo_world/annotated_image',
            self.queue_size
        )

        # Services
        self.srv_execute = self.create_service(
            SetBool,
            '/yolo_world/execute',
            self._cb_execute_manager
        )
        self.srv_classes = self.create_service(
            SetClasses,
            '/yolo_world/classes',
            self._cb_classes_manager
        )
        
        self.get_logger().info("YoloWorldRos2 node has been initialized")
    

    def bringup_model(self):
        self.get_logger().info(f"""
LOAD MODEL : {self.yolo_model_path}
DEVICE     : {self.device}
MIN CONF   : {self.detect_conf}                               
        """)
        return YOLO(self.yolo_model_path)
    

    def _cb_execute_manager(self, req: SetBool.Request, res: SetBool.Response):
        """Service to pause/resume detection"""
        if req.data:
            if not hasattr(self, 'model'):
                self.model = self.bringup_model()
            self.execute = True
            res.message = f"Resumed detection with {self.yolo_model_path}"
        else:
            self.execute = False
            res.message = 'Stopped detection'
        
        res.success = True
        return res
    

    def _cb_classes_manager(self, req: SetClasses.Request, res: SetClasses.Response):
        """Service to dynamic change class prompts"""
        classes = req.classes
        self.detect_conf = req.conf
        try:
            if hasattr(self, 'model'):
                self.get_logger().info(f"""
SET CLASSES ...
{classes}
CONF: {self.detect_conf}
                """)

                if not any(classes):
                    self.get_logger().warn('No classes declared. Resetting to default classes.')
                    # Reloading model resets classes
                    del self.model
                    self.model = self.bringup_model()
                else:
                    self.model.set_classes(classes) 
                
                res.success = True
            else:
                self.get_logger().warn('Model not initialized.')
                res.success = False
        
        except RuntimeError as e:
            self.get_logger().error(f'Invalid classes configuration: {e}')
            res.success = False

        return res
        

    def image_callback(self, msg: Image):
        if not self.execute:
            return

        # Rate limiting check
        current_time = time.time()
        if current_time - self.last_process_time < self.min_frame_interval:
            return
        self.last_process_time = current_time

        try:
            # ROS Image -> OpenCV Image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Run YOLO-World Tracking
            # persist=True is crucial for ID consistency between frames
            results = self.model.track(
                cv_image, 
                verbose=False, 
                conf=self.detect_conf, 
                persist=True,
                device=self.device
            )
            
            # Prepare Output Message
            obj_array = Object2DArray()
            obj_array.header = msg.header
            
            result = results[0]
            
            # Check if detections exist
            if result.boxes is not None and len(result.boxes) > 0:
                # Iterate through detected boxes
                for box in result.boxes:
                    obj = Object2D()
                    
                    # Bounding Box Coordinates
                    x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy().astype(int)
                    obj.x_min = int(x_min)
                    obj.y_min = int(y_min)
                    obj.x_max = int(x_max)
                    obj.y_max = int(y_max)
                    
                    # Center Coordinates
                    obj.x_center = int((x_min + x_max) / 2)
                    obj.y_center = int((y_min + y_max) / 2)
                    
                    # Confidence and Class
                    obj.conf = float(box.conf)
                    obj.class_name = result.names[int(box.cls)]
                    
                    # Tracking ID (If available)
                    if box.id is not None:
                        obj.tracking_id = int(box.id)
                    else:
                        obj.tracking_id = -1
                    
                    obj_array.objects.append(obj)

                # Publish detection results
                self.publisher_.publish(obj_array)
                
                # Draw and Publish Annotated Image
                if self.publish_debug_image:
                    annotated_frame = result.plot()
                    img_msg = self.bridge.cv2_to_imgmsg(annotated_frame, encoding="bgr8")
                    img_msg.header = msg.header
                    self.image_pub_.publish(img_msg)

        except Exception as e:
            self.get_logger().error(f"Error in image_callback: {str(e)}")

def main(args=None):
    rclpy.init(args=args)
    node = YoloWorldRos2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()