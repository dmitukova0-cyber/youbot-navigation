#!/usr/bin/env python3

import math
import random

import rospy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PointStamped


class GazeboObjectTracker:
    """Test-only adapter from Gazebo ground truth to the predictor interface."""

    def __init__(self, *, model_name=None, fixed_frame=None, output="/tracked_object/position",
                 noise_std=0., seed=42):
        if not rospy.core.is_initialized():
            rospy.init_node("gazebo_object_tracker")
        # Синтетический датчик и регистратор истины имеют независимые темы.
        self.model_name = model_name or rospy.get_param("~model_name", "linear_test_object")
        self.fixed_frame = (fixed_frame or rospy.get_param("~fixed_frame", "youbot/odom")).lstrip("/")
        if not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")
        self.noise_std = noise_std
        self.rng = random.Random(seed)
        # Gazebo planar_move publishes world-aligned XY in youbot/odom.
        # Other frames require an explicit transform, never a relabel.
        if self.fixed_frame not in ("world", "youbot/odom"):
            raise ValueError("ground-truth adapter requires world or world-aligned youbot/odom")
        publish_rate = float(rospy.get_param("~publish_rate", 20.0))
        if publish_rate <= 0.0:
            raise ValueError("publish_rate must be positive")
        self.publish_period = rospy.Duration(1.0 / publish_rate)
        self.last_publish_stamp = None
        self.publisher = rospy.Publisher(
            output, PointStamped, queue_size=10
        )
        self.subscription = rospy.Subscriber("/gazebo/model_states", ModelStates, self.states_callback)

    def states_callback(self, message):
        stamp = rospy.Time.now()
        if self.last_publish_stamp is not None and stamp < self.last_publish_stamp:
            self.last_publish_stamp = None
        if (
            self.last_publish_stamp is not None
            and stamp - self.last_publish_stamp < self.publish_period
        ):
            return

        try:
            index = message.name.index(self.model_name)
        except ValueError:
            rospy.logwarn_throttle(2.0, "Gazebo model '%s' is not available", self.model_name)
            return

        pose = message.pose[index]
        point = PointStamped()
        # ModelStates has no header. Time.now() is ROS simulation time here.
        point.header.stamp = stamp
        point.header.frame_id = self.fixed_frame
        point.point.x = pose.position.x
        point.point.y = pose.position.y
        point.point.z = pose.position.z
        if self.noise_std:
            point.point.x += self.rng.gauss(0., self.noise_std)
            point.point.y += self.rng.gauss(0., self.noise_std)
        self.publisher.publish(point)
        self.last_publish_stamp = stamp


if __name__ == "__main__":
    try:
        GazeboObjectTracker()
        rospy.spin()
    except (rospy.ROSInterruptException, ValueError) as error:
        rospy.logerr(str(error))
