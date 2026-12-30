#!/usr/bin/env python3

import rospy
from nav_msgs.msg import Odometry

rospy.init_node("real_static_pose")

pub = rospy.Publisher(
    "/real_test/odom",
    Odometry,
    queue_size=10
)

rate = rospy.Rate(10)

while not rospy.is_shutdown():

    msg = Odometry()

    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = "laser"
    msg.child_frame_id = "base_link"

    msg.pose.pose.position.x = -0.18
    msg.pose.pose.position.y = 0.0
    msg.pose.pose.position.z = 0.0

    msg.pose.pose.orientation.w = 1.0

    pub.publish(msg)

    rate.sleep()