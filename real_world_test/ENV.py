#!/usr/bin/env python
# coding: utf-8

from __future__ import print_function

import sys
import numpy as np

# Ensure NumPy loads from the virtual environment before ROS packages.
sys.path.append("/usr/lib/python3/dist-packages")

from geometry_msgs.msg import Twist, Pose
from sensor_msgs.msg import LaserScan, Image
from cv_bridge import CvBridge, CvBridgeError
from keras.utils import to_categorical
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState

import cv2
import matplotlib.pyplot as plt
import math
import random
import rospy
import std_msgs.msg
import select
import termios
import tty
import time
###########################################################################
###########################################################################


class environment():
    def __init__(self): 
        self.vel_pid = PID()
        
        # set the action table
        self.cmd_vel = rospy.Publisher('/bebop/cmd_vel',Twist, queue_size=10)
        self.twist = Twist()
        self.speed = [0.3, 0.0]
        self.action_table = [0.1, 0.1, 0.0, 0.2, -0.2, 0.0, -0.10, 0.10]        
        
    def control(self, action):
        if action < 3:
            self.speed[0] = self.action_table[action]
            self.speed[1] = 0.0
            self.twist = Twist()
        else:
            self.speed[1] = self.action_table[action]
        vel_command = self.vel_pid.velocity_control(self.speed)
        
        self.twist.linear.x = vel_command[0]
        self.twist.linear.y = vel_command[1]
        self.twist.linear.z = vel_command[2]
        self.twist.angular.x = vel_command[3]
        self.twist.angular.y = vel_command[4]
        self.twist.angular.z = vel_command[5]
        self.cmd_vel.publish(self.twist)
        return self.speed
