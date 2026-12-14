#!/usr/bin/env python3

import rospy
from gazebo_msgs.srv import SpawnModel, DeleteModel
from geometry_msgs.msg import Pose


def make_box_sdf(name, sx, sy, sz, r, g, b):
    return f"""
<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <geometry>
          <box>
            <size>{sx} {sy} {sz}</size>
          </box>
        </geometry>
      </collision>
      <visual name="visual">
        <geometry>
          <box>
            <size>{sx} {sy} {sz}</size>
          </box>
        </geometry>
        <material>
          <ambient>{r} {g} {b} 1</ambient>
          <diffuse>{r} {g} {b} 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def spawn_box(spawn_srv, delete_srv, name, x, y, sx, sy, sz, color):
    try:
        delete_srv(name)
    except Exception:
        pass

    pose = Pose()
    pose.position.x = x
    pose.position.y = y
    pose.position.z = sz / 2.0

    r, g, b = color
    sdf = make_box_sdf(name, sx, sy, sz, r, g, b)

    response = spawn_srv(name, sdf, "", pose, "world")
    rospy.loginfo("%s: success=%s, status=%s", name, response.success, response.status_message)


def main():
    rospy.init_node("spawn_obstacles")

    rospy.loginfo("Waiting for Gazebo services...")
    rospy.wait_for_service("/gazebo/spawn_sdf_model")
    rospy.wait_for_service("/gazebo/delete_model")

    spawn_srv = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    delete_srv = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)

    obstacles = [
        # name, x, y, sx, sy, sz, color
        ("obstacle_1", 1.5, 0.0, 0.5, 1.2, 0.8, (1.0, 0.0, 0.0)),
        ("obstacle_2", 2.5, 0.9, 0.6, 0.6, 0.8, (0.0, 0.0, 1.0)),
        ("obstacle_3", 3.2, -0.8, 0.6, 0.6, 0.8, (0.0, 0.8, 0.0)),
        ("obstacle_4", 4.0, 0.0, 0.4, 1.0, 0.8, (1.0, 0.6, 0.0)),
    ]

    for obs in obstacles:
        spawn_box(spawn_srv, delete_srv, *obs)

    rospy.loginfo("All obstacles spawned.")


if __name__ == "__main__":
    main()
