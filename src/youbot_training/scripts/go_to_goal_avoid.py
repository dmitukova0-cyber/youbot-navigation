import math
import rospy
import tf
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class YoubotGoToGoalAvoid:
    def __init__(self):
        rospy.init_node("youbot_go_to_goal_avoid")

        self.goal_x = rospy.get_param("~goal_x", 4.5)
        self.goal_y = rospy.get_param("~goal_y", 0.0)

        self.max_vx = rospy.get_param("~max_vx", 0.35)
        self.max_vy = rospy.get_param("~max_vy", 0.25)
        self.max_wz = rospy.get_param("~max_wz", 0.6)

        self.k_linear = rospy.get_param("~k_linear", 0.45)
        self.k_angular = rospy.get_param("~k_angular", 0.9)

        self.goal_tolerance = rospy.get_param("~goal_tolerance", 0.18)
        self.safe_distance = rospy.get_param("~safe_distance", 0.75)

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.have_odom = False
        self.scan = None

        self.cmd_pub = rospy.Publisher("/youbot/cmd_vel", Twist, queue_size=10)

        rospy.Subscriber("/youbot/odom", Odometry, self.odom_callback)
        rospy.Subscriber("/youbot/scan_front", LaserScan, self.scan_callback)

    def odom_callback(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        quat = [q.x, q.y, q.z, q.w]
        _, _, self.yaw = tf.transformations.euler_from_quaternion(quat)

        self.have_odom = True

    def scan_callback(self, msg):
        self.scan = msg

    def clamp(self, value, min_value, max_value):
        return max(min_value, min(value, max_value))

    def normalize_angle(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def sector_min(self, angle_min_deg, angle_max_deg):
        if self.scan is None:
            return float("inf")

        result = float("inf")

        for i, r in enumerate(self.scan.ranges):
            if math.isinf(r) or math.isnan(r):
                continue

            angle = self.scan.angle_min + i * self.scan.angle_increment
            angle_deg = math.degrees(angle)

            if angle_min_deg <= angle_deg <= angle_max_deg:
                result = min(result, r)

        return result

    def make_stop_cmd(self):
        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.linear.y = 0.0
        cmd.angular.z = 0.0
        return cmd

    def run(self):
        rate = rospy.Rate(10)

        rospy.loginfo("Waiting for /youbot/odom and /youbot/scan_front...")

        while not rospy.is_shutdown() and (not self.have_odom or self.scan is None):
            rate.sleep()

        rospy.loginfo("Start moving to goal: x=%.2f, y=%.2f", self.goal_x, self.goal_y)

        while not rospy.is_shutdown():
            cmd = Twist()

            dx = self.goal_x - self.x
            dy = self.goal_y - self.y
            distance = math.sqrt(dx * dx + dy * dy)

            if distance < self.goal_tolerance:
                rospy.loginfo("Goal reached.")
                self.cmd_pub.publish(self.make_stop_cmd())
                break

            front = self.sector_min(-25, 25)
            left = self.sector_min(25, 80)
            right = self.sector_min(-80, -25)

            rospy.loginfo_throttle(
                1.0,
                "pos=(%.2f, %.2f), goal_dist=%.2f, front=%.2f, left=%.2f, right=%.2f",
                self.x, self.y, distance, front, left, right
            )

            if front < self.safe_distance:
                # Препятствие впереди: обходим в сторону, где свободнее
                cmd.linear.x = 0.0

                if left > right:
                    cmd.linear.y = 0.22
                    cmd.angular.z = 0.35
                else:
                    cmd.linear.y = -0.22
                    cmd.angular.z = -0.35

            else:
                # Движение к цели.
                # Переводим вектор до цели из мировой системы координат в систему робота.
                cos_yaw = math.cos(self.yaw)
                sin_yaw = math.sin(self.yaw)

                target_x_robot = cos_yaw * dx + sin_yaw * dy
                target_y_robot = -sin_yaw * dx + cos_yaw * dy

                cmd.linear.x = self.clamp(self.k_linear * target_x_robot, -self.max_vx, self.max_vx)
                cmd.linear.y = self.clamp(self.k_linear * target_y_robot, -self.max_vy, self.max_vy)

                target_yaw = math.atan2(dy, dx)
                yaw_error = self.normalize_angle(target_yaw - self.yaw)
                cmd.angular.z = self.clamp(self.k_angular * yaw_error, -self.max_wz, self.max_wz)

            self.cmd_pub.publish(cmd)
            rate.sleep()

        self.cmd_pub.publish(self.make_stop_cmd())


if __name__ == "__main__":
    try:
        node = YoubotGoToGoalAvoid()
        node.run()
    except rospy.ROSInterruptException:
        pass
