#!/usr/bin/env python
# coding: utf-8

import csv
import os
import sys
import time
from collections import deque
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rospy
import tensorflow as tf
from gazebo_msgs.msg import ModelStates
from keras import backend as K
from keras.layers import Input, Conv2D, Dense, Flatten, Lambda
from keras.models import Model
from sensor_msgs.msg import Image, LaserScan

from ENV import ENV


# ---------------------------------------------------------------------------
# Evaluation settings
# ---------------------------------------------------------------------------

STATE_HEIGHT = 128
STATE_WIDTH = 160
STATE_FRAMES = 8
ACTION_SIZE = 15

CONTROL_HZ = 5
MAX_STEPS_PER_EPISODE = 2000
NUMBER_OF_EPISODES = 10

DEPTH_TOPIC = "/estimated_depth"
LASER_TOPIC = "/scan"
MODEL_STATES_TOPIC = "/gazebo/model_states"

OUTPUT_DIR = "./test_results"
CSV_PATH = os.path.join(
    OUTPUT_DIR,
    os.path.splitext(os.path.basename(sys.argv[1]))[0] + "_evaluation.csv"
)
# This must match the action ordering used in ENV.py and during training:
# linear velocity is the outer loop; angular velocity is the inner loop.
LINEAR_VELOCITIES = [0.8, 0.4, 0.0]
ANGULAR_VELOCITIES = [-0.5, -0.25, 0.0, 0.25, 0.5]
EXPECTED_ACTION_TABLE = [
    (linear, angular)
    for linear in LINEAR_VELOCITIES
    for angular in ANGULAR_VELOCITIES
]


# ---------------------------------------------------------------------------
# ROS sensor state
# ---------------------------------------------------------------------------

bridge = CvBridge()

estimated_depth = None
laser_ranges = None
model_pose = None
model_orientation = None
model_velocity = None
model_yaw_rate = None


def depth_callback(msg):
    global estimated_depth
    try:
        frame = bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        frame = np.asarray(frame, dtype=np.float32)

        if frame.shape != (STATE_HEIGHT, STATE_WIDTH):
            rospy.logerr_throttle(
                5.0,
                "Expected /estimated_depth shape (128, 160), received %s"
                % (frame.shape,)
            )
            return

        frame = np.nan_to_num(frame, nan=5.0, posinf=5.0, neginf=0.0)
        estimated_depth = frame

    except CvBridgeError as exc:
        rospy.logerr("Could not convert /estimated_depth: %s" % exc)


def laser_callback(msg):
    global laser_ranges
    laser_ranges = np.asarray(msg.ranges, dtype=np.float32)


def model_states_callback(msg):
    global model_pose, model_orientation, model_velocity, model_yaw_rate

    # Match the model name used by the original Gazebo test script.
    matches = [i for i, name in enumerate(msg.name) if "quadrotor" in name]
    if not matches:
        return

    idx = matches[0]
    model_pose = msg.pose[idx].position
    model_orientation = msg.pose[idx].orientation

    twist = msg.twist[idx]
    model_velocity = float(
        np.sqrt(twist.linear.x ** 2 + twist.linear.y ** 2)
    )
    model_yaw_rate = float(twist.angular.z)


def wait_for_sensors(timeout=15.0):
    """Wait until the depth image, LiDAR scan, and model pose are available."""
    start = time.time()
    while not rospy.is_shutdown():
        if (estimated_depth is not None and laser_ranges is not None
                and model_pose is not None and model_orientation is not None):
            return
        if time.time() - start > timeout:
            raise RuntimeError(
                "Timed out waiting for /estimated_depth, /scan, or "
                "/gazebo/model_states. Check that Gazebo and the YOLO depth "
                "node are running."
            )
        rospy.sleep(0.1)


def get_fresh_depth(timeout=10.0):
    """Get one fresh estimated-depth message and return a validated frame."""
    msg = rospy.wait_for_message(DEPTH_TOPIC, Image, timeout=timeout)
    frame = bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
    frame = np.asarray(frame, dtype=np.float32)

    if frame.shape != (STATE_HEIGHT, STATE_WIDTH):
        raise ValueError(
            "/estimated_depth must be 128x160; received %s" % (frame.shape,)
        )

    return np.nan_to_num(frame, nan=5.0, posinf=5.0, neginf=0.0)


def get_lidar_minimum(scan):
    """Use the same central LiDAR sector as the original reward function."""
    values = np.asarray(scan, dtype=np.float32).copy()
    values[np.isinf(values)] = 30.0
    values[np.isnan(values)] = 30.0
    values = values[300:800]

    if values.size == 0:
        raise ValueError("LiDAR scan does not contain indices 300:800")

    return float(np.min(values))


# ---------------------------------------------------------------------------
# Reward / termination logic retained from the original Gazebo test script
# ---------------------------------------------------------------------------
def crash_check(laser_data, velocity, theta, delta_depth):
    laser_sensor = np.array(laser_data)
    laser_index = np.isinf(laser_sensor)
    laser_sensor[laser_index] = 30
    laser_sensor = np.array(laser_sensor[300:800])

    done = False
    vel_flag = False

    depth_value = np.min(laser_sensor) / 2.0

    # Zone 1 reward
    if depth_value >= 0.5:
        depth_reward = 0.2 * (velocity / 0.8)
        vel_flag = True

    # Zone 2 reward
    else:
        vel_factor = np.cos(velocity)
        _depth_reward = depth_value * vel_factor + delta_depth
        depth_reward = np.min([0.4, _depth_reward])
        vel_flag = False

    # Collision reward
    if np.min(laser_sensor) <= 0.6:
        done = True
        vel_flag = False

    # Velocity reward
    if done:
        reward = -1.0
    else:
        if vel_flag:
            vel_reward = velocity * np.cos(theta) * 0.2
        else:
            vel_reward = 0

        reward = depth_reward + vel_reward

    return done, reward, np.min(laser_sensor), depth_value


def depth_change(depth, previous_depth):
    eta = 0.35
    delta_depth = eta * np.sign(depth - previous_depth)
    return delta_depth

# ---------------------------------------------------------------------------
# D3QN inference model
# ---------------------------------------------------------------------------

class TestAgent:
    def __init__(self, action_size=ACTION_SIZE):
        self.state_size = (STATE_HEIGHT, STATE_WIDTH, STATE_FRAMES)
        self.action_size = action_size
        self.model = self.build_model()

    def build_model(self):
        input_layer = Input(shape=self.state_size)

        h1 = Conv2D(
            32, (8, 8), strides=(8, 8),
            activation="relu", name="conv1"
        )(input_layer)

        h2 = Conv2D(
            64, (4, 4), strides=(2, 2),
            activation="relu", name="conv2"
        )(h1)

        h3 = Conv2D(
            64, (3, 3), strides=(1, 1),
            activation="relu", name="conv3"
        )(h2)

        context = Flatten(name="flatten")(h3)

        value_hidden = Dense(
            512, activation="relu", name="value_fc"
        )(context)

        value = Dense(1, name="value")(value_hidden)

        action_hidden = Dense(
            512, activation="relu", name="action_fc"
        )(context)

        action = Dense(
            self.action_size, name="action"
        )(action_hidden)

        action_mean = Lambda(
            lambda x: tf.compat.v1.reduce_mean(
                x, axis=1, keepdims=True
            ),
            name="action_mean"
        )(action)

        output = Lambda(
            lambda x: x[0] + x[1] - x[2],
            name="output"
        )([action, value, action_mean])

        model = Model(inputs=input_layer, outputs=output)

        return model
    def load_model(self, checkpoint_path):
        self.model.load_weights(checkpoint_path, by_name=True)
        rospy.loginfo("Loaded checkpoint: %s" % checkpoint_path)

    def get_action(self, history):
        # Deterministic evaluation: no epsilon-greedy/random action branch.
        q_values = self.model.predict(history, verbose=0)

        print("Q-values:", np.round(q_values[0], 3))
        return int(np.argmax(q_values[0]))


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print(
            "Usage: python test_D3QN_YOLO.py "
            "save_model/YOUR_CHECKPOINT.h5"
        )
        return

    checkpoint_path = sys.argv[1]
    if not os.path.isfile(checkpoint_path):
        raise IOError("Checkpoint file not found: %s" % checkpoint_path)

    rospy.init_node("test_d3qn_yolo", anonymous=True)

    # Reproduce the same randomized spawn sequence for A and B.
    np.random.seed(42)

    env = ENV()
    agent = TestAgent(action_size=ACTION_SIZE)
    agent.load_model(checkpoint_path)

    rospy.Subscriber(
        DEPTH_TOPIC, Image, depth_callback, queue_size=1, buff_size=2**24
    )
    rospy.Subscriber(
        LASER_TOPIC, LaserScan, laser_callback, queue_size=1
    )
    rospy.Subscriber(
        MODEL_STATES_TOPIC, ModelStates, model_states_callback, queue_size=1
    )

    rospy.loginfo("Waiting for Gazebo and YOLO depth sensors...")
    wait_for_sensors()

    # Check action table ordering against ENV.py before moving the drone.
    env_action_table = getattr(env, "action_table", None)
    if env_action_table is not None:
        actual = [tuple(pair) for pair in env_action_table]
        if len(actual) != ACTION_SIZE:
            raise ValueError(
                "ENV.py action_table has %d actions; expected %d"
                % (len(actual), ACTION_SIZE)
            )
        if not np.allclose(np.asarray(actual), np.asarray(EXPECTED_ACTION_TABLE)):
            raise ValueError(
                "ENV.py action_table ordering/values do not match the "
                "15-action training configuration. Do not run evaluation "
                "until they match."
            )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rate = rospy.Rate(CONTROL_HZ)

    with open(CSV_PATH, "w") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "episode", "checkpoint", "steps", "total_reward",
            "collision", "minimum_lidar_m", "mean_lidar_min_m",
            "action_counts"
        ])

        for episode in range(1, NUMBER_OF_EPISODES + 1):
            if rospy.is_shutdown():
                break

            # Preserve the reset call used by the supplied Gazebo test script.
            wait_for_sensors()
            env.reset_sim(model_pose, model_orientation)
            rospy.sleep(1.0)

            # Start the 8-frame state with the first post-reset depth frame.
            first_frame = get_fresh_depth()
            history = np.repeat(
                first_frame[:, :, np.newaxis],
                STATE_FRAMES,
                axis=2
            )

            episode_reward = 0.0
            action_counts = np.zeros(ACTION_SIZE, dtype=np.int32)
            lidar_minima = []
            collision = False
            steps = 0
            previous_lidar_min = None
            delta_depth = 0.0

            rospy.loginfo("Starting evaluation episode %d" % episode)

            while not rospy.is_shutdown() and steps < MAX_STEPS_PER_EPISODE:
                # HxWx8, then batch dimension: 1x128x160x8
                state = np.expand_dims(history, axis=0).astype(np.float32)

                action = agent.get_action(state)
                action_counts[action] += 1
                linear_velocity, angular_velocity = EXPECTED_ACTION_TABLE[action]

                # Inspect the latest YOLO estimated-depth frame in the state.
                latest_depth = history[:, :, 0]

                # Use the center region to reduce the influence of image-edge artifacts.
                center_depth = latest_depth[32:96, 40:120]

                # Print the selected action and sensor measurements.
                print(
                    "Step %d | Action %d | Linear: %.2f | Angular: %.2f | "
                    "YOLO depth min: %.2f m | YOLO center median: %.2f m"
                    % (
                        steps + 1,
                        action,
                        linear_velocity,
                        angular_velocity,
                        np.min(latest_depth),
                        np.median(center_depth)
                    ),
                    flush=True
                )

                # ENV.Control maps this discrete action to simultaneous
                # linear.x and angular.z velocity commands.
                env.Control(action)

                # Wait for the next estimated-depth frame and LiDAR sample.
                next_frame = get_fresh_depth()
                scan_msg = rospy.wait_for_message(
                    LASER_TOPIC, LaserScan, timeout=10.0
                )

                velocity = model_velocity if model_velocity is not None else 0.0
                yaw_rate = model_yaw_rate if model_yaw_rate is not None else 0.0

                min_lidar = get_lidar_minimum(scan_msg.ranges)

                if previous_lidar_min is None:
                    delta_depth = 0.0
                else:
                    delta_depth = depth_change(min_lidar, previous_lidar_min)

                done, reward, min_lidar, _ = crash_check(
                    scan_msg.ranges, velocity, yaw_rate, delta_depth
                )

                previous_lidar_min = min_lidar

                next_history = np.concatenate(
                    [
                        next_frame[:, :, np.newaxis],
                        history[:, :, :STATE_FRAMES - 1]
                    ],
                    axis=2
                )

                history = next_history
                episode_reward += reward
                lidar_minima.append(min_lidar)
                steps += 1

                if done:
                    collision = True
                    break

                rate.sleep()

            mean_lidar = (
                float(np.mean(lidar_minima)) if lidar_minima else float("nan")
            )
            writer.writerow([
                episode,
                checkpoint_path,
                steps,
                episode_reward,
                collision,
                min(lidar_minima) if lidar_minima else float("nan"),
                mean_lidar,
                action_counts.tolist()
            ])
            csv_file.flush()

            rospy.loginfo(
                "Episode %d | steps=%d | reward=%.3f | collision=%s | "
                "min LiDAR=%.3f m | mean LiDAR=%.3f m | actions=%s"
                % (
                    episode, steps, episode_reward, collision,
                    min(lidar_minima) if lidar_minima else float("nan"),
                    mean_lidar, action_counts.tolist()
                )
            )

    rospy.loginfo("Evaluation results saved to %s" % CSV_PATH)


if __name__ == "__main__":
    main()
