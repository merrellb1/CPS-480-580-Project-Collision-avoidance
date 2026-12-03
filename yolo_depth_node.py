#!/usr/bin/env python3

import os
import numpy as np
import cv2

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from ultralytics import YOLO


MODEL_PATH = os.path.expanduser(
    "~/CPS_580/CPS-480-580-Project-Collision-avoidance/"
    "yolo26n-depth.pt"
)
drone_mask = np.load("drone_mask.npy").astype(bool)

if drone_mask.shape != (128, 160):
    raise ValueError("Drone mask has incorrect dimensions.")

rospy.loginfo("Drone depth mask loaded.")

print("Loading YOLO depth model...")

model = YOLO(MODEL_PATH)
model.to("cuda:0")

print("YOLO depth model loaded.")


def callback_camera(msg):
    try:
        # Convert ROS RGB image into a NumPy array.
        image = bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="rgb8"
        )

        # Estimate depth using YOLO.
        result = model.predict(
            source=image,
            device=0,
            verbose=False
        )[0]

        depth = result.depth.data.cpu().numpy()

        # Resize to the D3QN's expected dimensions.
        depth = cv2.resize(
            depth,
            (160, 128),
            interpolation=cv2.INTER_LINEAR
        )

        depth = np.asarray(depth, dtype=np.float32)
        # Replace drone pixels with the median surrounding scene depth.
        replacement = np.median(depth[~drone_mask])
        depth[drone_mask] = replacement
        # Publish estimated depth.
        depth_msg = bridge.cv2_to_imgmsg(
            depth,
            encoding="32FC1"
        )

        depth_msg.header = msg.header

        depth_publisher.publish(depth_msg)

        rospy.loginfo_throttle(
            5,
            "Published YOLO estimated depth. "
            "Range: %.2f - %.2f m",
            float(np.min(depth)),
            float(np.max(depth))
        )

    except Exception as error:
        rospy.logerr(
            "YOLO depth estimation failed: %s",
            error
        )


if __name__ == "__main__":
    rospy.init_node("yolo_depth_node")

    bridge = CvBridge()

    depth_publisher = rospy.Publisher(
        "/estimated_depth",
        Image,
        queue_size=1
    )

    rospy.Subscriber(
        "/camera/rgb/image_raw",
        Image,
        callback_camera,
        queue_size=1
    )

    rospy.loginfo("YOLO depth ROS node started.")

    rospy.spin()
