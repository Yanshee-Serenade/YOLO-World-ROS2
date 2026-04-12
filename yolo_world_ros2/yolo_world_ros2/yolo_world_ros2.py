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

        # Track post-processing keeps Ultralytics tracking, but presents stable,
        # compact point-of-interest IDs to downstream consumers.
        self.neutral_class_name = "poi"
        self.raw_to_small_id = {}
        self.next_small_id = 1
        self.active_tracks = {}
        self.lost_tracks = {}
        self.dedup_iou_threshold = 0.6
        self.lost_track_max_age = 1.0
        self.reid_border_fraction = 0.1
        self.reid_distance_fraction = 0.15
        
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

    def _box_iou(self, box_a, box_b):
        x_left = max(box_a[0], box_b[0])
        y_top = max(box_a[1], box_b[1])
        x_right = min(box_a[2], box_b[2])
        y_bottom = min(box_a[3], box_b[3])

        if x_right <= x_left or y_bottom <= y_top:
            return 0.0

        intersection = (x_right - x_left) * (y_bottom - y_top)
        area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
        area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def _deduplicate_detections(self, detections):
        kept = []
        for detection in sorted(detections, key=lambda item: item['conf'], reverse=True):
            if any(
                self._box_iou(detection['bbox'], kept_detection['bbox'])
                > self.dedup_iou_threshold
                for kept_detection in kept
            ):
                continue
            kept.append(detection)
        return kept

    def _is_near_image_border(self, center, width, height):
        margin_x = width * self.reid_border_fraction
        margin_y = height * self.reid_border_fraction
        return (
            center[0] < margin_x
            or center[0] > width - margin_x
            or center[1] < margin_y
            or center[1] > height - margin_y
        )

    def _prune_lost_tracks(self, current_time):
        expired_ids = [
            small_id
            for small_id, track in self.lost_tracks.items()
            if current_time - track['lost_time'] > self.lost_track_max_age
        ]
        for small_id in expired_ids:
            self.lost_tracks.pop(small_id, None)

    def _assign_small_id(self, raw_id, center, image_shape):
        if raw_id is not None and raw_id in self.raw_to_small_id:
            small_id = self.raw_to_small_id[raw_id]
            self.lost_tracks.pop(small_id, None)
            return small_id

        height, width = image_shape[:2]
        max_distance = ((width ** 2 + height ** 2) ** 0.5) * self.reid_distance_fraction
        best_small_id = None
        best_distance = None

        if not self._is_near_image_border(center, width, height):
            for lost_small_id, lost_track in self.lost_tracks.items():
                distance = np.hypot(
                    center[0] - lost_track['center'][0],
                    center[1] - lost_track['center'][1]
                )
                if distance <= max_distance and (
                    best_distance is None or distance < best_distance
                ):
                    best_small_id = lost_small_id
                    best_distance = distance

        if best_small_id is not None:
            small_id = best_small_id
            old_raw_id = self.lost_tracks[small_id].get('raw_id')
            if old_raw_id is not None:
                self.raw_to_small_id.pop(old_raw_id, None)
            self.lost_tracks.pop(small_id, None)
        else:
            small_id = self.next_small_id
            self.next_small_id += 1

        if raw_id is not None:
            self.raw_to_small_id[raw_id] = small_id
        return small_id

    def _update_track_memory(self, detections, current_time):
        seen_small_ids = set()
        for detection in detections:
            small_id = detection['small_id']
            self.active_tracks[small_id] = {
                'bbox': detection['bbox'],
                'center': detection['center'],
                'raw_id': detection['raw_id'],
                'last_seen': current_time,
            }
            seen_small_ids.add(small_id)

        for small_id in list(self.active_tracks.keys()):
            if small_id in seen_small_ids:
                continue
            track = self.active_tracks.pop(small_id)
            track['lost_time'] = current_time
            self.lost_tracks[small_id] = track

    def _color_for_id(self, small_id):
        return (
            int((37 * small_id) % 155 + 80),
            int((17 * small_id) % 155 + 80),
            int((97 * small_id) % 155 + 80),
        )

    def _draw_annotations(self, cv_image, objects):
        annotated_frame = cv_image.copy()
        for obj in objects:
            color = self._color_for_id(obj.tracking_id)
            cv2.rectangle(
                annotated_frame,
                (obj.x_min, obj.y_min),
                (obj.x_max, obj.y_max),
                color,
                2
            )
            cv2.circle(
                annotated_frame,
                (obj.x_center, obj.y_center),
                3,
                color,
                -1
            )

            label = f"id: {obj.tracking_id}"
            label_origin = (obj.x_min, max(15, obj.y_min - 6))
            cv2.putText(
                annotated_frame,
                label,
                label_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA
            )
        return annotated_frame
        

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
                detections = []
                for box in result.boxes:
                    x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy().astype(int)
                    raw_id = int(box.id.item()) if box.id is not None else None
                    bbox = (int(x_min), int(y_min), int(x_max), int(y_max))
                    center = (
                        int((x_min + x_max) / 2),
                        int((y_min + y_max) / 2)
                    )
                    detections.append({
                        'bbox': bbox,
                        'center': center,
                        'conf': float(box.conf.item()),
                        'raw_id': raw_id,
                    })

                detections = self._deduplicate_detections(detections)
                self._prune_lost_tracks(current_time)

                for detection in detections:
                    detection['small_id'] = self._assign_small_id(
                        detection['raw_id'],
                        detection['center'],
                        cv_image.shape
                    )

                    obj = Object2D()
                    obj.x_min = detection['bbox'][0]
                    obj.y_min = detection['bbox'][1]
                    obj.x_max = detection['bbox'][2]
                    obj.y_max = detection['bbox'][3]
                    obj.x_center = detection['center'][0]
                    obj.y_center = detection['center'][1]
                    obj.conf = detection['conf']
                    obj.class_name = self.neutral_class_name
                    obj.tracking_id = detection['small_id']
                    obj_array.objects.append(obj)

                self._update_track_memory(detections, current_time)

                # Publish detection results
                self.publisher_.publish(obj_array)
                
                # Draw and Publish Annotated Image
                if self.publish_debug_image:
                    annotated_frame = self._draw_annotations(
                        cv_image,
                        obj_array.objects
                    )
                    img_msg = self.bridge.cv2_to_imgmsg(annotated_frame, encoding="bgr8")
                    img_msg.header = msg.header
                    self.image_pub_.publish(img_msg)
            else:
                self._update_track_memory([], current_time)
                self.publisher_.publish(obj_array)
                if self.publish_debug_image:
                    img_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding="bgr8")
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
