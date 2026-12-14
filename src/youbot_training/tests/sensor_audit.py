#!/usr/bin/env python3
"""Launch existing simulation and measure stability and four physical lidar ranges."""
import json, math, os, signal, subprocess, time
from pathlib import Path
import rospy, tf, rospkg
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, JointState
from gazebo_msgs.srv import SpawnModel, DeleteModel, GetModelState
from geometry_msgs.msg import Pose
from tf.transformations import euler_from_quaternion, quaternion_from_euler

out=Path(__file__).resolve().parents[1]/"validation"
out.mkdir(exist_ok=True)
log=open(str(out/"sensor_gazebo.log"),"w")
proc=subprocess.Popen(["roslaunch","youbot_training","linear_prediction.launch","gui:=false","youbot_model:="+rospkg.RosPack().get_path("youbot_description")+"/robots/youbot_base.urdf.xacro"],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result={}
try:
 import xmlrpc.client
 deadline=time.monotonic()+60
 while True:
  if proc.poll() is not None: raise RuntimeError("roslaunch exited before ROS master became ready")
  try:
   xmlrpc.client.ServerProxy("http://localhost:11311").getUri("audit")
   break
  except OSError:
   if time.monotonic()>deadline: raise RuntimeError("ROS master startup timeout")
   time.sleep(.2)
 rospy.init_node("sensor_audit",anonymous=True)
 rospy.wait_for_service("/gazebo/spawn_sdf_model",timeout=60)
 listener=tf.TransformListener()
 rospy.wait_for_message("/youbot/odom",Odometry,timeout=45)
 time.sleep(8)
 poses=[]
 for i in range(5):
  m=rospy.wait_for_message("/youbot/odom",Odometry,timeout=10)
  q=m.pose.pose.orientation
  angles=euler_from_quaternion([q.x,q.y,q.z,q.w])
  poses.append([m.pose.pose.position.x,m.pose.pose.position.y,*angles])
  time.sleep(.3)
 result["poses"]=poses
 result["stable"]=max(abs(p[j]) for p in poses for j in (2,3))<.05 and math.hypot(poses[-1][0]-poses[0][0],poses[-1][1]-poses[0][1])<.01
 print("STABILITY",result,flush=True)
 scan=rospy.wait_for_message("/youbot/scan_front",LaserScan,timeout=10)
 result["scan"]={k:getattr(scan,k) for k in ["range_min","range_max","angle_min","angle_max","angle_increment"]}
 result["scan"]["frame"]=scan.header.frame_id
 result["scan"]["samples"]=len(scan.ranges)
 result["topics"]=rospy.get_published_topics()
 result["ranges"]=[]
 if not result["stable"]:
  raise RuntimeError("Physical robot is unstable; range test refused")
 spawn=rospy.ServiceProxy("/gazebo/spawn_sdf_model",SpawnModel)
 delete=rospy.ServiceProxy("/gazebo/delete_model",DeleteModel)
 listener.waitForTransform("youbot/odom",scan.header.frame_id,rospy.Time(0),rospy.Duration(10))
 for distance in [.5,1.,2.,3.]:
  trans,rot=listener.lookupTransform("youbot/odom",scan.header.frame_id,rospy.Time(0))
  yaw=euler_from_quaternion(rot)[2]
  pose=Pose()
  pose.position.x=trans[0]+(distance+.05)*math.cos(yaw)
  pose.position.y=trans[1]+(distance+.05)*math.sin(yaw)
  pose.position.z=.5
  q=quaternion_from_euler(0,0,yaw)
  pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=q
  sdf='<sdf version="1.6"><model name="audit_range_target"><static>true</static><link name="link"><collision name="c"><geometry><box><size>0.1 0.6 1.0</size></box></geometry></collision><visual name="v"><geometry><box><size>0.1 0.6 1.0</size></box></geometry></visual></link></model></sdf>'
  target_name="audit_range_target_"+str(int(distance*10))
  response=spawn(target_name,sdf.replace("audit_range_target",target_name),"",pose,"world")
  assert response.success,response.status_message
  try:
   threshold=rospy.Time.now()+rospy.Duration(.4)
   deadline=time.monotonic()+15
   while True:
    s=rospy.wait_for_message("/youbot/scan_front",LaserScan,timeout=10)
    if s.header.stamp >= threshold: break
    if time.monotonic()>deadline: raise RuntimeError("No fresh scan after spawn")
   k=round(-s.angle_min/s.angle_increment)
   actual=s.ranges[k]
   result["ranges"].append({"expected":distance,"measured":actual,"error":actual-distance})
   print("RANGE",result["ranges"][-1],flush=True)
   assert abs(actual-distance)<.03
  finally:
   delete(target_name)
 result["passed"]=True
except Exception as e:
 result["error"]=str(e)
 result["passed"]=False
 print("AUDIT FAILED",repr(e),flush=True)
finally:
 (out/"sensor_audit.json").write_text(json.dumps(result,indent=2))
 if proc.poll() is None: os.killpg(proc.pid,signal.SIGINT)
 try: proc.wait(timeout=20)
 except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGTERM)
 log.close()
if not result["passed"]: raise SystemExit(1)
