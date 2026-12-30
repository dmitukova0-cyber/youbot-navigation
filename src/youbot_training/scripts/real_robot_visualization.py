#!/usr/bin/env python3

import rospy
import tf2_ros

from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker

rospy.init_node("real_robot_visualization")

# Статическое преобразование координат
broadcaster = tf2_ros.StaticTransformBroadcaster()

transform = TransformStamped()

transform.header.stamp = rospy.Time.now()
transform.header.frame_id = "laser"
transform.child_frame_id = "base_link"

transform.transform.translation.x = -0.18
transform.transform.translation.y = 0.0
transform.transform.translation.z = 0.0

transform.transform.rotation.w = 1.0

broadcaster.sendTransform(transform)

# Публикация модели корпуса
pub = rospy.Publisher(
    "/real_test/robot_marker",
    Marker,
    queue_size=1,
    latch=True
)

marker = Marker()

marker.header.frame_id = "base_link"

marker.ns = "youbot"
marker.id = 0

marker.type = Marker.CUBE
marker.action = Marker.ADD

marker.pose.orientation.w = 1.0

# Габариты платформы
marker.scale.x = 0.580
marker.scale.y = 0.376
marker.scale.z = 0.10

# Цвет корпуса
marker.color.r = 0.1
marker.color.g = 0.4
marker.color.b = 1.0
marker.color.a = 0.8

rate = rospy.Rate(5)

while not rospy.is_shutdown():

    marker.header.stamp = rospy.Time.now()

    pub.publish(marker)

    rate.sleep()