#!/usr/bin/env python3
"""Exercise actual ROS predictor nodes on identical deterministic measurements."""
import os, signal, subprocess, time, json, xmlrpc.client
from pathlib import Path
os.environ["ROS_MASTER_URI"]="http://localhost:11321"
import rospy
import numpy as np
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Path as RosPath
out=Path(__file__).resolve().parents[1]/"validation"
out.mkdir(exist_ok=True)
log=open(str(out/"predictors_ros.log"),"w")
processes=[]
def start(args):
 p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); processes.append(p); return p
try:
 master=start(["roscore","-p","11321"])
 deadline=time.monotonic()+20
 while True:
  try: xmlrpc.client.ServerProxy(os.environ["ROS_MASTER_URI"]).getUri("test"); break
  except OSError:
   if time.monotonic()>deadline: raise RuntimeError("master timeout")
   time.sleep(.1)
 rospy.init_node("compare_predictors")
 received={m:{} for m in ("linear","kalman")}
 velocity={m:{} for m in received}
 def receive(m,msg): received[m][msg.header.stamp.to_nsec()]=msg
 def recv_velocity(m,msg): velocity[m][msg.header.stamp.to_nsec()]=[msg.twist.linear.x,msg.twist.linear.y]
 subs=[]
 for m in received:
  subs.append(rospy.Subscriber("/prediction/"+m+"/path",RosPath,lambda msg,m=m:receive(m,msg),queue_size=1000))
  subs.append(rospy.Subscriber("/prediction/"+m+"/velocity",TwistStamped,lambda msg,m=m:recv_velocity(m,msg),queue_size=1000))
 pub=rospy.Publisher("/test/position",PointStamped,queue_size=100)
 results={}
 for case,noise in [("constant",0.),("noisy",.05),("velocity_change",.05)]:
  nodes=[start(["rosrun","youbot_training",m+"_predictor.py","_input_topic:=/test/position"]) for m in received]
  deadline=time.monotonic()+15
  while pub.get_num_connections()<2:
   if time.monotonic()>deadline: raise RuntimeError("predictor connection timeout")
   time.sleep(.05)
  time.sleep(.3)
  for m in received: received[m].clear(); velocity[m].clear()
  truth={}; rng=np.random.RandomState(42); xy=np.zeros(2)
  for k in range(300):
   v=np.array([.5,-.2]) if case!="velocity_change" or k<150 else np.array([.1,.4])
   xy=xy+v*.05; z=xy+rng.normal(0,noise,2)
   msg=PointStamped(); msg.header.frame_id="youbot/odom"; msg.header.stamp=rospy.Time.from_sec(100+k*.05)
   msg.point.x,msg.point.y=z
   truth[msg.header.stamp.to_nsec()]=(xy.copy(),v,k)
   pub.publish(msg); time.sleep(.012)
  time.sleep(.4)
  results[case]={}
  for m in received:
   errors=[]; verr=[]
   for stamp,path in received[m].items():
    if stamp not in truth or stamp not in velocity[m]: continue
    xy,v,k=truth[stamp]
    if k<50 or (case=="velocity_change" and 130<=k<150): continue
    assert path.header.frame_id=="youbot/odom"
    assert all(b.header.stamp>a.header.stamp for a,b in zip(path.poses,path.poses[1:]))
    pose=min(path.poses,key=lambda p:abs((p.header.stamp-path.header.stamp).to_sec()-1.))
    dt=(pose.header.stamp-path.header.stamp).to_sec()
    errors.append(np.sum((np.array([pose.pose.position.x,pose.pose.position.y])-xy-v*dt)**2))
    verr.append((np.array(velocity[m][stamp])-v)**2)
   assert len(errors)>200,(case,m,len(errors))
   results[case][m]={"samples":len(errors),"position_rmse_1s":float(np.sqrt(np.mean(errors))),"velocity_rmse_xy":np.sqrt(np.mean(verr,axis=0)).tolist()}
  for n in nodes: os.killpg(n.pid,signal.SIGINT); n.wait(timeout=8)
  print(case,results[case],flush=True)
 assert results["constant"]["linear"]["position_rmse_1s"]<.001
 assert results["constant"]["kalman"]["position_rmse_1s"]<.01
 assert results["noisy"]["kalman"]["position_rmse_1s"]<results["noisy"]["linear"]["position_rmse_1s"]
 (out/"predictor_comparison.json").write_text(json.dumps(results,indent=2))
finally:
 for p in reversed(processes):
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGINT)
   try: p.wait(timeout=10)
   except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGTERM)
 log.close()
