#!/usr/bin/env python3

import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import DeleteModel, SpawnModel
from geometry_msgs.msg import Pose


BOX_SDF = """
<sdf version="1.6">
  <model name="linear_test_object">
    <static>false</static>
    <link name="link">
      <gravity>false</gravity>
      <collision name="collision">
        <geometry><box><size>0.4 0.4 0.5</size></box></geometry>
      </collision>
      <visual name="visual">
        <geometry><box><size>0.4 0.4 0.5</size></box></geometry>
        <material>
          <ambient>0.9 0.1 0.1 1</ambient>
          <diffuse>0.9 0.1 0.1 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


class MovingTestObject:
    def __init__(self):
        rospy.init_node("moving_test_object")
        self.model_name = rospy.get_param("~model_name", "linear_test_object")
        self.speed = abs(float(rospy.get_param("~speed", 0.5)))
        self.min_x = float(rospy.get_param("~min_x", -2.0))
        self.max_x = float(rospy.get_param("~max_x", 2.0))
        self.y = float(rospy.get_param("~y", 1.0))
        self.z = 0.25
        self.start_time = None

        if self.speed <= 0.0 or self.max_x <= self.min_x:
            raise ValueError("speed must be positive and max_x must be greater than min_x")

        rospy.wait_for_service("/gazebo/spawn_sdf_model")
        spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        try:
            rospy.wait_for_service("/gazebo/delete_model")
            rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)(self.model_name)
        except rospy.ServiceException:
            pass

        initial_pose = Pose()
        initial_pose.position.x = self.min_x
        initial_pose.position.y = self.y
        initial_pose.position.z = self.z
        initial_pose.orientation.w = 1.0
        result = spawn(self.model_name, BOX_SDF, "", initial_pose, "world")
        if not result.success:
            raise RuntimeError(result.status_message)

        self.state_pub = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=1)
        self.start_time = rospy.Time.now()
        self.timer = rospy.Timer(rospy.Duration(0.05), self.update_position)
        rospy.loginfo(
            "Test object '%s': %.3f m/s between x=%.1f and x=%.1f",
            self.model_name,
            self.speed,
            self.min_x,
            self.max_x,
        )

    def update_position(self, event):
        elapsed = max(0.0, (event.current_real - self.start_time).to_sec())
        travel = self.speed * elapsed
        span = self.max_x - self.min_x
        leg = int(travel / span)
        offset = travel % span
        x = self.min_x + offset if leg % 2 == 0 else self.max_x - offset

        state = ModelState()
        state.model_name = self.model_name
        state.pose.position.x = x
        state.pose.position.y = self.y
        state.pose.position.z = self.z
        state.pose.orientation.w = 1.0
        state.twist.linear.x = self.speed if leg % 2 == 0 else -self.speed
        state.reference_frame = "world"
        self.state_pub.publish(state)


if __name__ == "__main__":
    try:
        MovingTestObject()
        rospy.spin()
    except (rospy.ROSInterruptException, ValueError, RuntimeError) as error:
        rospy.logerr(str(error))
