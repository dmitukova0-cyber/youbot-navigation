#!/usr/bin/env python3

import math
import rospy
import tf
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


class YoubotWaypointFollower:
    def __init__(self):
        rospy.init_node("youbot_waypoint_follower")

        self.cmd_pub = rospy.Publisher("/youbot/cmd_vel", Twist, queue_size=10)
        rospy.Subscriber("/youbot/odom", Odometry, self.odom_callback)

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.have_odom = False

        # Точки траектории в мировой системе координат Gazebo.
        # Эти точки ведут робота вокруг препятствий.
        self.waypoints = [
            (0.7, -1.0),
            (1.7, -1.3),
            (2.7, -1.4),
            (3.8, -1.4),
            (4.8, -0.8),
            (5.2, 0.0),
        ]

        self.current_waypoint = 0

        self.goal_tolerance = 0.15

        self.k_linear = 0.6
        self.k_angular = 1.2

        self.max_vx = 0.35
        self.max_vy = 0.30
        self.max_wz = 0.7

    def odom_callback(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        quaternion = [q.x, q.y, q.z, q.w]
        _, _, self.yaw = tf.transformations.euler_from_quaternion(quaternion)

        self.have_odom = True

    def clamp(self, value, min_value, max_value):
        return max(min_value, min(value, max_value))

    def normalize_angle(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def stop_robot(self):
        cmd = Twist()
        self.cmd_pub.publish(cmd)

    def run(self):
        rate = rospy.Rate(20)

        rospy.loginfo("Waiting for odometry...")
        while not rospy.is_shutdown() and not self.have_odom:
            rate.sleep()

        rospy.loginfo("Odometry received. Starting trajectory.")

        while not rospy.is_shutdown():
            if self.current_waypoint >= len(self.waypoints):
                rospy.loginfo("Trajectory completed.")
                self.stop_robot()
                break

            goal_x, goal_y = self.waypoints[self.current_waypoint]

            dx = goal_x - self.x
            dy = goal_y - self.y
            distance = math.sqrt(dx * dx + dy * dy)

            if distance < self.goal_tolerance:
                rospy.loginfo(
                    "Waypoint %d reached: x=%.2f, y=%.2f",
                    self.current_waypoint + 1,
                    goal_x,
                    goal_y
                )
                self.current_waypoint += 1
                self.stop_robot()
                rospy.sleep(0.3)
                continue

            # Перевод ошибки положения из мировой системы координат
            # в систему координат робота.
            cos_yaw = math.cos(self.yaw)
            sin_yaw = math.sin(self.yaw)

            target_x_robot = cos_yaw * dx + sin_yaw * dy
            target_y_robot = -sin_yaw * dx + cos_yaw * dy

            cmd = Twist()

            cmd.linear.x = self.clamp(
                self.k_linear * target_x_robot,
                -self.max_vx,
                self.max_vx
            )

            cmd.linear.y = self.clamp(
                self.k_linear * target_y_robot,
                -self.max_vy,
                self.max_vy
            )

            target_yaw = math.atan2(dy, dx)
            yaw_error = self.normalize_angle(target_yaw - self.yaw)

            cmd.angular.z = self.clamp(
                self.k_angular * yaw_error,
                -self.max_wz,
                self.max_wz
            )

            rospy.loginfo_throttle(
                1.0,
                "pos=(%.2f, %.2f), target=(%.2f, %.2f), dist=%.2f, cmd=(%.2f, %.2f, %.2f)",
                self.x,
                self.y,
                goal_x,
                goal_y,
                distance,
                cmd.linear.x,
                cmd.linear.y,
                cmd.angular.z
            )

            self.cmd_pub.publish(cmd)
            rate.sleep()

        self.stop_robot()


if __name__ == "__main__":
    try:
        follower = YoubotWaypointFollower()
        follower.run()
    except rospy.ROSInterruptException:
        pass