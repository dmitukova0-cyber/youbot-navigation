#!/usr/bin/env python3
"""Exercise actual ROS predictor nodes on identical deterministic measurements."""
import os, signal, subprocess, time, json, xmlrpc.client, math, socket
from pathlib import Path
with socket.socket() as sock:
 sock.bind(("127.0.0.1",0))
 port=sock.getsockname()[1]
port=int(os.environ.get("YOUBOT_ROS_TEST_PORT") or port)
os.environ["ROS_MASTER_URI"]="http://127.0.0.1:"+str(port)
os.environ["ROS_HOSTNAME"]="127.0.0.1"
os.environ.pop("ROS_IP",None)
import rospy
import numpy as np
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Path as RosPath
from rosgraph_msgs.msg import Clock
out=Path(os.environ.get("YOUBOT_VALIDATION_DIR", Path(__file__).resolve().parents[1]/"validation"))
out.mkdir(exist_ok=True)
log=open(str(out/"predictors_ros.log"),"w")
processes=[]
def start(args):
 p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); processes.append(p); return p
try:
 master=start(["roscore","-p",str(port)])
 deadline=time.monotonic()+20
 while True:
  try: xmlrpc.client.ServerProxy(os.environ["ROS_MASTER_URI"]).getUri("test"); break
  except OSError:
   if time.monotonic()>deadline: raise RuntimeError("master timeout")
   time.sleep(.1)
 rospy.set_param("/use_sim_time",True)
 rospy.init_node("compare_predictors")
 received={m:{} for m in ("linear","kalman","potential")}
 velocity={m:{} for m in received}
 positions={m:{} for m in received}
 revoked=[]
 def receive(m,msg):
  if not msg.poses:
   if m=="potential": revoked.append(msg.header.stamp.to_nsec())
   return
  received[m][msg.header.stamp.to_nsec()]=msg
 def recv_velocity(m,msg): velocity[m][msg.header.stamp.to_nsec()]=[msg.twist.linear.x,msg.twist.linear.y]
 subs=[]
 for m in received:
  subs.append(rospy.Subscriber("/prediction/"+m+"/path",RosPath,lambda msg,m=m:receive(m,msg),queue_size=1000))
  subs.append(rospy.Subscriber("/prediction/"+m+"/velocity",TwistStamped,lambda msg,m=m:recv_velocity(m,msg),queue_size=1000))
  subs.append(rospy.Subscriber("/prediction/"+m+"/position",PointStamped,
                               lambda msg,m=m:positions[m].update({msg.header.stamp.to_nsec():msg}),
                               queue_size=1000))
 pub=rospy.Publisher("/test/position",PointStamped,queue_size=100)
 clock=rospy.Publisher("/clock",Clock,queue_size=10,latch=True)
 mapping=rospy.Publisher("/map",OccupancyGrid,queue_size=1,latch=True)
 def set_clock(sec):
  # Даём отдельным процессам принять /clock перед сообщением измерения.
  clock.publish(Clock(rospy.Time.from_sec(sec)))
  time.sleep(.018)
 def send(sec,x,y,acknowledge=("potential",)):
  set_clock(sec+.01)
  msg=PointStamped()
  msg.header.frame_id="youbot/odom"
  msg.header.stamp=rospy.Time.from_sec(sec)
  msg.point.x,msg.point.y=x,y
  stamp=msg.header.stamp.to_nsec()
  deadline=time.monotonic()+3
  while True:
   pub.publish(msg)
   until=min(deadline,time.monotonic()+.07)
   while time.monotonic()<until:
    if all(stamp in received[m] and stamp in velocity[m] for m in acknowledge):
     return msg
    time.sleep(.003)
   if time.monotonic()>=deadline:
    missing=[m for m in acknowledge if stamp not in received[m] or stamp not in velocity[m]]
    raise AssertionError(f'No predictor response at {sec}: {missing}')
   # /clock and input use distinct TCPROS subscriptions. A node may receive
   # the input first under host load. Retry at the same simulated timestamp.
   set_clock(sec+.01)
 results={}
 for index,(case,noise) in enumerate([("constant",0.),("noisy",.05),("velocity_change",.05)]):
  nodes=[start(["rosrun","youbot_training",m+"_predictor.py","_input_topic:=/test/position"]) for m in received]
  deadline=time.monotonic()+15
  expected=[sub for sub in subs if '/linear/position' not in sub.name]
  while pub.get_num_connections()<len(received) or not all(sub.get_num_connections() for sub in expected):
   if time.monotonic()>deadline: raise RuntimeError("predictor connection timeout")
   time.sleep(.05)
  time.sleep(.3)
  for m in received: received[m].clear(); velocity[m].clear(); positions[m].clear()
  truth={}; rng=np.random.RandomState(42); xy=np.zeros(2)
  for k in range(300):
   v=np.array([.5,-.2]) if case!="velocity_change" or k<150 else np.array([.1,.4])
   xy=xy+v*.05; z=xy+rng.normal(0,noise,2)
   expected_methods=tuple(received) if k else ('kalman','potential')
   msg=send(100+index*20+k*.05,*z,acknowledge=expected_methods)
   truth[msg.header.stamp.to_nsec()]=(xy.copy(),v,k)
   time.sleep(.005)
  time.sleep(.4)
  results[case]={}
  for m in received:
   errors=[]; verr=[]
   if m=="potential":
    first=received[m][min(truth)]
    assert len(first.poses)>2 and first.poses[0].header.stamp==first.header.stamp
    assert velocity[m][min(truth)]==[0.,0.]
    assert positions[m][min(truth)].header.frame_id=="youbot/odom"
    assert (first.poses[-1].header.stamp-first.header.stamp).to_sec()==3.
   for stamp,path in list(received[m].items()):
    if stamp not in truth or stamp not in velocity[m]: continue
    xy,v,k=truth[stamp]
    if k<50: continue
    assert path.header.frame_id=="youbot/odom"
    assert all(b.header.stamp>a.header.stamp for a,b in zip(path.poses,path.poses[1:]))
    pose=min(path.poses,key=lambda p:abs((p.header.stamp-path.header.stamp).to_sec()-1.))
    dt=(pose.header.stamp-path.header.stamp).to_sec()
    target=truth.get(pose.header.stamp.to_nsec())
    if target is None: continue
    errors.append(np.sum((np.array([pose.pose.position.x,pose.pose.position.y])-target[0])**2))
    verr.append((np.array(velocity[m][stamp])-v)**2)
   assert len(errors)>200,(case,m,len(errors))
   results[case][m]={"samples":len(errors),"position_rmse_1s":float(np.sqrt(np.mean(errors))),"velocity_rmse_xy":np.sqrt(np.mean(verr,axis=0)).tolist()}
  for n in nodes: os.killpg(n.pid,signal.SIGINT); n.wait(timeout=8)
  print(case,results[case],flush=True)
 assert results["constant"]["linear"]["position_rmse_1s"]<.001
 assert results["constant"]["kalman"]["position_rmse_1s"]<.01
 assert results["noisy"]["kalman"]["position_rmse_1s"]<results["noisy"]["linear"]["position_rmse_1s"]
 # Карта и криволинейный прогноз проверяются отдельно от статистики.
 node=start(["rosrun","youbot_training","potential_predictor.py","_input_topic:=/test/position"])
 deadline=time.monotonic()+10
 while pub.get_num_connections()<1:
  if time.monotonic()>deadline: raise RuntimeError("potential connection timeout")
  time.sleep(.05)
 from geometry_msgs.msg import PoseStamped
 from nav_msgs.msg import Odometry
 from youbot_training.planning import Grid, Trajectory, segment_safe, space_time_astar
 planner=start(["rosrun","youbot_training","space_time_astar.py","_prediction_method:=potential",
                "_planning_lead_time:=0.6","_robot_radius:=0.04","_dynamic_obstacle_radius:=0.12",
                "_safety_margin:=0.02","_robot_speed:=0.5","_planning_horizon:=2.8"])
 plans=[]
 plan_sub=rospy.Subscriber("/planner/path",RosPath,lambda msg:plans.append(msg),queue_size=10)
 odometry=rospy.Publisher("/youbot/odom",Odometry,queue_size=1)
 goal_pub=rospy.Publisher("/move_base_simple/goal",PoseStamped,queue_size=1,latch=True)
 deadline=time.monotonic()+10
 while not min(mapping.get_num_connections(),odometry.get_num_connections(),goal_pub.get_num_connections()):
  if time.monotonic()>deadline: raise RuntimeError("planner connection timeout")
  time.sleep(.05)
 grid_msg=OccupancyGrid()
 grid_msg.header.frame_id="youbot/odom"
 grid_msg.info.width,grid_msg.info.height,grid_msg.info.resolution=20,20,.1
 grid_msg.info.origin.position.x,grid_msg.info.origin.position.y=-1.,-1.
 grid_msg.info.origin.orientation.w=1.
 grid_msg.data=[100 if row in range(4,17) and col in range(16,18) else 0
                for row in range(20) for col in range(20)]
 mapping.publish(grid_msg)
 time.sleep(.15)
 for i in range(16):
  last=send(200.+i*.05,0.,-.35+i*.02)
 time.sleep(.22)
 key=last.header.stamp.to_nsec()
 path=received["potential"][key]
 assert path.poses[-1].pose.position.x<-.02
 forecast=Trajectory([(p.header.stamp.to_sec(),p.pose.position.x,p.pose.position.y) for p in path.poses])
 # A* получает именно траекторию опубликованной темы, с её интерполяцией.
 odom=Odometry()
 odom.header=last.header
 odom.pose.pose.position.x,odom.pose.pose.position.y=-.75,-.75
 odom.pose.pose.orientation.w=1.
 goal=PoseStamped()
 goal.header=last.header
 goal.pose.position.x,goal.pose.position.y=-.35,-.75
 goal.pose.orientation.w=1.
 odometry.publish(odom)
 goal_pub.publish(goal)
 for offset in (.12,.23,.34,.44):
  set_clock(last.header.stamp.to_sec()+offset)
  time.sleep(.11)
  if any(m.poses for m in plans): break
 timed=next((m for m in plans if m.poses),None)
 assert timed is not None, "no route from potential path"
 resolution=float(np.float32(grid_msg.info.resolution))  # Тип поля в сообщении ROS.
 grid=Grid(20,20,resolution,grid_msg.data,(-1.,-1.),
           robot_radius=.04+math.sqrt(2)*resolution/2)
 start=timed.header.stamp.to_sec()
 radius=.04+.12+.02+grid.res/math.sqrt(2)
 expected=space_time_astar(grid,grid.cell(-.75,-.75),grid.cell(-.35,-.75),
                           [forecast],start,.2,.5,2.8,radius)
 actual=[(p.header.stamp.to_sec(),p.pose.position.x,p.pose.position.y) for p in timed.poses]
 assert expected
 np.testing.assert_allclose([grid.world(c[:2]) for c in expected], [p[1:] for p in actual],
                            atol=1e-7, rtol=0.)
 np.testing.assert_allclose([start+c[2]*.2 for c in expected], [p[0] for p in actual],
                            atol=1e-7, rtol=0.)
 assert all(segment_safe(a[1:],b[1:],a[0],b[0],[forecast],radius) for a,b in zip(actual,actual[1:]))
 # Дубликат и сообщение из прошлого не меняют оценку.
 count=len(received["potential"])
 pub.publish(last)
 old=PointStamped()
 old.header.frame_id="youbot/odom"
 old.header.stamp=last.header.stamp-rospy.Duration(.01)
 old.point.x=100.
 pub.publish(old)
 time.sleep(.1)
 assert len(received["potential"])==count
 set_clock(202.)
 time.sleep(.2)
 assert key in revoked, "lost object was not invalidated"
 after_gap=send(202.1,0.,-.2)
 time.sleep(.15)
 assert velocity["potential"][after_gap.header.stamp.to_nsec()]==[0.,0.]
 before_reset_count=len(received["potential"])
 set_clock(2.)
 time.sleep(.1)
 reset=send(2.1,0.,0.)
 time.sleep(.2)
 assert len(received["potential"])==before_reset_count+1
 assert velocity["potential"][reset.header.stamp.to_nsec()]==[0.,0.]
 results["potential_integration"]={"curved_samples":len(forecast.samples),
                                   "planned_waypoints":len(actual),
                                   "lost_and_reset":True}
 (out/"predictor_comparison.json").write_text(json.dumps(results,indent=2))
finally:
 for p in reversed(processes):
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGINT)
   try: p.wait(timeout=10)
   except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGTERM)
 log.close()
