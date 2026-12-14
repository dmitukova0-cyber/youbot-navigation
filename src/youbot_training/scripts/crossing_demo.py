#!/usr/bin/env python3
"""Known-map Gazebo experiment: one static obstacle and one moving obstacle."""
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SpawnModel
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from visualization_msgs.msg import Marker
from std_msgs.msg import Float64


def box_sdf(name, sx, sy, sz, color, static=True):
    return ('<sdf version="1.6"><model name="%s"><static>%s</static>'
            '<link name="link"><gravity>false</gravity><collision name="collision">'
            '<geometry><box><size>%s %s %s</size></box></geometry></collision>'
            '<visual name="visual"><geometry><box><size>%s %s %s</size>'
            '</box></geometry><material><ambient>%s</ambient><diffuse>%s'
            '</diffuse></material></visual></link></model></sdf>') % (
                name, str(static).lower(), sx, sy, sz, sx, sy, sz, color, color)


class CrossingDemo:
    def __init__(self):
        rospy.init_node('crossing_demo')
        self.frame = 'youbot/odom'
        self.goal_sent = False
        self.odom = None
        rospy.Subscriber('/youbot/odom', Odometry,
                         lambda msg: setattr(self, 'odom', msg))
        self.map_pub = rospy.Publisher('/map', OccupancyGrid, queue_size=1, latch=True)
        self.goal_pub = rospy.Publisher('/move_base_simple/goal', PoseStamped,
                                        queue_size=1, latch=True)
        self.marker_pub = rospy.Publisher('/tracked_object/marker', Marker, queue_size=1)
        self.state_pub = rospy.Publisher('/gazebo/set_model_state', ModelState, queue_size=1)
        self.epoch_pub = rospy.Publisher('/demo/epoch', Float64, queue_size=1, latch=True)

        rospy.wait_for_service('/gazebo/spawn_sdf_model')
        spawn = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)

        # Blue static box directly between the robot and the target.
        boxes = [('demo_static_1', 2.0, 0.0, 0.8, 1.4)]
        for name, x, y, sx, sy in boxes:
            pose = Pose()
            pose.position.x, pose.position.y = x, y
            pose.position.z = 0.4
            pose.orientation.w = 1.0
            result = spawn(name, box_sdf(name, sx, sy, 0.8,
                                         '0.3 0.3 0.8 1'), '', pose, 'world')
            if not result.success:
                raise RuntimeError(result.status_message)

        # Occupancy grid aligned with Gazebo world coordinates (0.2 m cells).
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
                x = grid.info.origin.position.x + (i + 0.5) * grid.info.resolution
                y = grid.info.origin.position.y + (j + 0.5) * grid.info.resolution
                occupied = any(
                    abs(x - bx) <= sx / 2 + 0.1
                    and abs(y - by) <= sy / 2 + 0.1
                    for _, bx, by, sx, sy in boxes
                )
                data.append(100 if occupied else 0)
        grid.data = data
        self.map_pub.publish(grid)

        # Red moving box crossing the robot's path beyond the static obstacle.
        pose = Pose()
        pose.position.x = 3.25
        pose.position.y = -1.65
        pose.position.z = 0.25
        pose.orientation.w = 1.0
        result = spawn('crossing_object', box_sdf('crossing_object', 0.4, 0.4,
                                                  0.5, '0.9 0.1 0.1 1', False),
                       '', pose, 'world')
        if not result.success:
            raise RuntimeError(result.status_message)

        self.epoch = rospy.Time.now()
        self.epoch_pub.publish(Float64(self.epoch.to_sec()))
        self.timer = rospy.Timer(rospy.Duration(0.05), self.tick)

    def tick(self, event):
        elapsed = (rospy.Time.now() - self.epoch).to_sec()
        state = ModelState()
        state.model_name = 'crossing_object'
        state.reference_frame = 'world'
        state.pose.position.x = 3.25
        state.pose.position.y = min(1.65, -1.65 + 0.3 * elapsed)
        state.pose.position.z = 0.25
        state.pose.orientation.w = 1.0
        state.twist.linear.y = 0.3 if elapsed < 11.0 else 0.0
        self.state_pub.publish(state)

        marker = Marker()
        marker.header.frame_id = self.frame
        marker.header.stamp = rospy.Time.now()
        marker.ns = 'object'
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose = state.pose
        marker.scale.x = marker.scale.y = 0.4
        marker.scale.z = 0.5
        marker.color.r = 1.0
        marker.color.a = 0.8
        self.marker_pub.publish(marker)

        if elapsed >= 2.0 and not self.goal_sent and self.odom is not None:
            goal = PoseStamped()
            goal.header.frame_id = self.frame
            goal.header.stamp = rospy.Time.now()
            goal.pose.position.x = 4.4
            goal.pose.position.y = 0.0
            goal.pose.orientation.w = 1.0
            self.goal_pub.publish(goal)
            self.goal_sent = True


if __name__ == '__main__':
    CrossingDemo()
    rospy.spin()
