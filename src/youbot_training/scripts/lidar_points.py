#!/usr/bin/env python3

import math

import rospy
from sensor_msgs.msg import LaserScan


def scan_callback(message: LaserScan) -> None:
    valid_measurements = [
        (index, distance)
        for index, distance in enumerate(message.ranges)
        if math.isfinite(distance)
        and message.range_min <= distance <= message.range_max
    ]

    if not valid_measurements:
        rospy.logwarn_throttle(
            1.0,
            "No finite lidar measurements",
        )
        return

    center_index = min(
        range(len(message.ranges)),
        key=lambda index: abs(message.angle_min + index * message.angle_increment),
    )
    center_angle = message.angle_min + center_index * message.angle_increment
    center_range = message.ranges[center_index]
    min_index, min_range = min(valid_measurements, key=lambda item: item[1])
    min_angle = message.angle_min + min_index * message.angle_increment

    rospy.loginfo_throttle(
        1.0,
        "frame=%s | points=%d | front=%.3f m at %.2f deg | "
        "min=%.3f m at %.2f deg | max=%.3f m",
        message.header.frame_id,
        len(valid_measurements),
        center_range,
        math.degrees(center_angle),
        min_range,
        math.degrees(min_angle),
        max(distance for _, distance in valid_measurements),
    )


def main() -> None:
    rospy.init_node("lidar_points")

    scan_topic = rospy.get_param("~scan_topic", "/youbot/scan_front")

    rospy.Subscriber(
        scan_topic,
        LaserScan,
        scan_callback,
    )

    rospy.spin()


if __name__ == "__main__":
    main()
