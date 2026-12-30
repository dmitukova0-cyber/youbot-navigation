#!/usr/bin/env python3

import rospy
import tf

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from youbot_training.planning import Grid, astar


class AstarPlanner:

    def __init__(self):
        rospy.init_node("astar_planner")

        self.map = None
        self.odom = None
        self.goal = None

        self.radius = float(
            rospy.get_param("~robot_radius", 0.35)
        )

        self.pub = rospy.Publisher(
            rospy.get_param("~path_topic", "/planner/static_path"),
            Path,
            queue_size=1,
            latch=True
        )

        rospy.Subscriber(
            rospy.get_param("~map_topic", "/map"),
            OccupancyGrid,
            self.set_map
        )

        rospy.Subscriber(
            rospy.get_param("~odom_topic", "/youbot/odom"),
            Odometry,
            self.set_odom
        )

        rospy.Subscriber(
            rospy.get_param("~goal_topic", "/move_base_simple/goal"),
            PoseStamped,
            self.set_goal
        )

    def set_map(self, m):
        self.map = m

    def set_odom(self, m):
        self.odom = m

    def set_goal(self, m):
        self.goal = m
        self.plan()

    def plan(self):

        if self.map is None or self.odom is None or self.goal is None:
            rospy.logwarn("Map, odometry and goal are required")
            return

        m = self.map
        goal = self.goal
        odom = self.odom

        path = Path()
        path.header.frame_id = m.header.frame_id
        path.header.stamp = rospy.Time.now()

        if (
            goal.header.frame_id != m.header.frame_id
            or odom.header.frame_id != m.header.frame_id
        ):
            rospy.logerr("Map, odometry and goal must share the fixed frame")
            self.pub.publish(path)
            return

        q = m.info.origin.orientation

        roll, pitch, yaw = tf.transformations.euler_from_quaternion(
            [q.x, q.y, q.z, q.w]
        )

        if abs(roll) + abs(pitch) > 1e-6:
            self.pub.publish(path)
            return

        try:
            grid = Grid(
                m.info.width,
                m.info.height,
                m.info.resolution,
                m.data,
                (
                    m.info.origin.position.x,
                    m.info.origin.position.y
                ),
                yaw,
                self.radius
            )

            start = grid.cell(
                odom.pose.pose.position.x,
                odom.pose.pose.position.y
            )

            finish = grid.cell(
                goal.pose.position.x,
                goal.pose.position.y
            )

            rospy.loginfo("Start cell: %s", start)
            rospy.loginfo("Goal cell: %s", finish)

            rospy.loginfo("Start free: %s", grid.free(start))
            rospy.loginfo("Goal free: %s", grid.free(finish))

            cells = astar(grid, start, finish)

            for cell in cells:
                p = PoseStamped()
                p.header = path.header

                p.pose.position.x, p.pose.position.y = grid.world(cell)
                p.pose.orientation.w = 1.0

                path.poses.append(p)

        except ValueError as e:
            rospy.logerr(str(e))

        self.pub.publish(path)

        rospy.loginfo("Static A*: %d waypoints", len(path.poses))


if __name__ == "__main__":
    AstarPlanner()
    rospy.spin()