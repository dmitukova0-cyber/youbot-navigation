from ros_harness import Harness
h=Harness('astar_ros')
try:
 import rospy, time
 from nav_msgs.msg import OccupancyGrid, Odometry, Path
 from geometry_msgs.msg import PoseStamped
 rospy.init_node('test_astar')
 h.start(['rosrun','youbot_training','astar_planner.py','_robot_radius:=0'])
 mp=rospy.Publisher('/map',OccupancyGrid,queue_size=1,latch=True)
 op=rospy.Publisher('/youbot/odom',Odometry,queue_size=1,latch=True)
 gp=rospy.Publisher('/move_base_simple/goal',PoseStamped,queue_size=1,latch=True)
 m=OccupancyGrid(); m.header.frame_id='youbot/odom'; m.info.width=m.info.height=10; m.info.resolution=1.; m.info.origin.orientation.w=1.
 m.data=[0]*100
 for y in range(9): m.data[y*10+5]=100
 o=Odometry(); o.header.frame_id=m.header.frame_id; o.pose.pose.position.x=o.pose.pose.position.y=1.5; o.pose.pose.orientation.w=1.
 g=PoseStamped(); g.header.frame_id=m.header.frame_id; g.pose.position.x=8.5; g.pose.position.y=1.5; g.pose.orientation.w=1.
 mp.publish(m); op.publish(o)
 time.sleep(2); gp.publish(g)
 path=rospy.wait_for_message('/planner/static_path',Path,timeout=15)
 assert path.poses and any(abs(p.pose.position.y-9.5)<1e-6 for p in path.poses)
 print('ROS static A*: valid path through only wall gap, waypoints',len(path.poses))
finally: h.close()
