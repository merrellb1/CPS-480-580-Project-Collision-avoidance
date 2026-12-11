#!/usr/bin/env python3

import numpy as np
import cv2

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


# --------------------------------------------------
# EXPERIMENT SETTINGS
# --------------------------------------------------

NOISE_STD = 0.01       # Gaussian noise standard deviation in meters
BLUR_KERNEL = (3, 3)   # Gaussian blur kernel
BLUR_SIGMA = 0.5       # Gaussian blur sigma


# --------------------------------------------------
# LOAD DRONE MASK
# --------------------------------------------------

drone_mask = np.load("drone_mask.npy").astype(bool)

if drone_mask.shape != (128, 160):
    raise ValueError("Drone mask has incorrect dimensions.")


# --------------------------------------------------
# DEPTH CALLBACK
# --------------------------------------------------

def callback_depth(msg):

    try:
        # Convert Gazebo ground-truth depth image.
        depth = bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="32FC1"
        )

        # Resize to D3QN's expected dimensions.
        depth = cv2.resize(
            depth,
            (160, 128),
            interpolation=cv2.INTER_LINEAR
        )

        depth = np.asarray(depth, dtype=np.float32)

        # Find valid scene depth values outside the drone mask.
        valid_pixels = (
            (~drone_mask) &
            np.isfinite(depth) &
            (depth > 0)
        )

        if not np.any(valid_pixels):
            rospy.logerr("No valid ground-truth depth pixels found.")
            return

        # Calculate median depth from valid scene pixels.
        replacement = np.median(depth[valid_pixels])

        # Replace drone pixels and invalid depth values.
        invalid_pixels = (
            ~np.isfinite(depth) |
            (depth <= 0)
        )

        depth[drone_mask] = replacement
        depth[invalid_pixels] = replacement

        # ------------------------------------------
        # ADD GAUSSIAN NOISE
        # ------------------------------------------

        noise = np.random.normal(
            loc=0.0,
            scale=NOISE_STD,
            size=depth.shape
        ).astype(np.float32)

        depth = depth + noise

        # Prevent negative or near-zero depth values.
        depth = np.maximum(depth, 0.05)

        # ------------------------------------------
        # APPLY GAUSSIAN BLUR
        # ------------------------------------------

        depth = cv2.GaussianBlur(
            depth,
            BLUR_KERNEL,
            BLUR_SIGMA
        )

        depth = depth.astype(np.float32)

        # ------------------------------------------
        # PUBLISH DEPTH IMAGE
        # ------------------------------------------

        depth_msg = bridge.cv2_to_imgmsg(
            depth,
            encoding="32FC1"
        )

        depth_msg.header = msg.header

        depth_publisher.publish(depth_msg)

        rospy.loginfo_throttle(
            5,
            "Published noisy ground-truth depth. "
            "Range: %.2f - %.2f m",
            float(np.min(depth)),
            float(np.max(depth))
        )

    except Exception as error:

        rospy.logerr(
            "Ground-truth depth processing failed: %s",
            error
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    rospy.init_node("ground_truth_depth_node")

    bridge = CvBridge()

    depth_publisher = rospy.Publisher(
        "/estimated_depth",
        Image,
        queue_size=1
    )

    rospy.Subscriber(
        "/camera/depth/image_raw",
        Image,
        callback_depth,
        queue_size=1
    )

    rospy.loginfo("Ground-truth depth ROS node started.")
    rospy.loginfo("Using the same drone mask as the YOLO pipeline.")
    rospy.loginfo("Gaussian noise standard deviation: %.3f m", NOISE_STD)
    rospy.loginfo("Gaussian blur kernel: %s", str(BLUR_KERNEL))
    rospy.loginfo("Gaussian blur sigma: %.2f", BLUR_SIGMA)

    rospy.spin()