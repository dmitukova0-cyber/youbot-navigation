
#!/usr/bin/env python3
"""Статическое препятствие для KUKA youBot в Gazebo."""

import rospy
from gazebo_msgs.srv import SpawnModel
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry


def box_sdf(name, sx, sy, sz):
    return """
    <sdf version="1.6">
      <model name="{name}">
        <static>true</static>
        <link name="link">
          <collision name="collision">
            <geometry>
              <box><size>{sx} {sy} {sz}</size></box>
            </geometry>
          </collision>
          <visual name="visual">
            <geometry>
              <box><size>{sx} {sy} {sz}</size></box>
            </geometry>
            <material>
              <ambient>0.2 0.2 0.9 1</ambient>
              <diffuse>0.2 0.2 0.9 1</diffuse>
            </material>
          </visual>
        </link>
      </model>
    </sdf>
    """.format(name=name, sx=sx, sy=sy, sz=sz)


class StaticObstacleDemo:
    def __init__(self):
        rospy.init_node("static_obstacle_demo")

        self.frame = "youbot/odom"
        self.have_odom = False
        self.goal_sent = False

        rospy.Subscriber(
            "/youbot/odom",
            Odometry,
            self.odom_callback
        )

        self.map_pub = rospy.Publisher(
            "/map",
            OccupancyGrid,
            queue_size=1,
            latch=True
        )

        self.goal_pub = rospy.Publisher(
            "/move_base_simple/goal",
            PoseStamped,
            queue_size=1,
            latch=True
        )

        # Статическое препятствие
        self.box_x = 2.0
        self.box_y = 0.0
        self.box_sx = 0.8
        self.box_sy = 1.6
        self.box_sz = 0.8

        rospy.wait_for_service("/gazebo/spawn_sdf_model")
        spawn = rospy.ServiceProxy(
            "/gazebo/spawn_sdf_model",
            SpawnModel
        )

        pose = Pose()
        pose.position.x = self.box_x
        pose.position.y = self.box_y
        pose.position.z = self.box_sz / 2.0
        pose.orientation.w = 1.0

        result = spawn(
            "static_blue_obstacle",
            box_sdf(
                "static_blue_obstacle",
                self.box_sx,
                self.box_sy,
                self.box_sz
            ),
            "",
            pose,
            "world"
        )

        if not result.success:
            raise RuntimeError(result.status_message)

        rospy.loginfo("Static obstacle created")

        self.publish_map()

        self.timer = rospy.Timer(
            rospy.Duration(0.5),
            self.tick
        )

    def odom_callback(self, msg):
        self.have_odom = True

    def publish_map(self):
        grid = OccupancyGrid()

        grid.header.frame_id = self.frame
        grid.header.stamp = rospy.Time.now()

        grid.info.resolution = 0.2
        grid.info.width = 31
        grid.info.height = 21

        grid.info.origin.position.x = -1.1
        grid.info.origin.position.y = -2.1
        grid.info.origin.orientation.w = 1.0

        data = []

        for j in range(grid.info.height):
            for i in range(grid.info.width):

                x = -1.0 + i * 0.2
                y = -2.0 + j * 0.2

                occupied = (
                    abs(x - self.box_x)
                    <= self.box_sx / 2.0 + 0.1
                    and
                    abs(y - self.box_y)
                    <= self.box_sy / 2.0 + 0.1
                )

                data.append(100 if occupied else 0)

        grid.data = data
        self.map_pub.publish(grid)

        rospy.loginfo("Occupancy grid published")

    def tick(self, event):
        if self.goal_sent or not self.have_odom:
            return

        # Цель находится за препятствием
        goal = PoseStamped()
        goal.header.frame_id = self.frame
        goal.header.stamp = rospy.Time.now()

        goal.pose.position.x = 4.2
        goal.pose.position.y = 0.0
        goal.pose.orientation.w = 1.0

        self.goal_pub.publish(goal)
        self.goal_sent = True

        rospy.loginfo(
            "Goal published: x=4.2, y=0.0"
        )


if __name__ == "__main__":
    StaticObstacleDemo()
    rospy.spin()
