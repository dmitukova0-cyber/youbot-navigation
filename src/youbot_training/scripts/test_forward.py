#!/usr/bin/env python3

import rospy
from geometry_msgs.msg import Twist


def main():
    rospy.init_node("test_forward")

    pub = rospy.Publisher("/youbot_base/mecanum_drive_controller/cmd_vel", Twist, queue_size=10)

    rospy.sleep(1.0) 

    cmd = Twist()
    cmd.linear.x = 0.2   # 0.2 м/с вперёд
    cmd.linear.y = 0.0
    cmd.angular.z = 0.0

    rospy.loginfo("Едем вперёд 2 секунды")

    start_time = rospy.Time.now()

    rate = rospy.Rate(20)

    while not rospy.is_shutdown():
        if (rospy.Time.now() - start_time).to_sec() >= 2.0:
            break

        pub.publish(cmd)
        rate.sleep()

    stop = Twist()
    pub.publish(stop)

    rospy.sleep(0.2)

    rospy.loginfo("Стоп")


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass