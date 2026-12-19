#!/usr/bin/env python3
import os,sys,time,json,math,subprocess
from pathlib import Path
from ros_harness import Harness
method=sys.argv[1] if len(sys.argv)>1 else 'kalman'
source=sys.argv[2] if len(sys.argv)>2 else 'ground_truth'
execute=(source=='ground_truth' or (len(sys.argv)>3 and sys.argv[3]=='execute'))
h=Harness('gazebo_'+method+'_'+source)
result={"method":method,"source":source}
try:
 import rospy
 from nav_msgs.msg import Path as RosPath,Odometry,OccupancyGrid
 from geometry_msgs.msg import PointStamped
 from sensor_msgs.msg import LaserScan,JointState
 from gazebo_msgs.msg import ModelStates
 from std_msgs.msg import String,Float64
 rospy.set_param('/use_sim_time',True)
 rospy.init_node('integration_audit')
 samples=[]; paths={}; status=[]; epochs=[]; positions=[]; scan_stamps=[]; joint_stamps=[]; odom_stamps=[]
 current={'truth':None,'odom':None}
 def states(m):
  if 'crossing_object' in m.name and '/youbot' in m.name:
   a=m.pose[m.name.index('crossing_object')].position; b=m.pose[m.name.index('/youbot')].position
   current['truth']=(a.x,a.y)
   samples.append([rospy.Time.now().to_sec(),b.x,b.y,a.x,a.y,math.hypot(a.x-b.x,a.y-b.y)])
 def tracked(m):
  if current['truth'] is not None:
   positions.append([m.header.stamp.to_sec(),m.point.x,m.point.y,*current['truth']])
 subs=[rospy.Subscriber('/gazebo/model_states',ModelStates,states),rospy.Subscriber('/planner/path',RosPath,lambda m:paths.update(timed=m) if m.poses else None),rospy.Subscriber('/planner/static_path',RosPath,lambda m:paths.update(static=m)),rospy.Subscriber('/planner/execution_status',String,lambda m:status.append(m.data)),rospy.Subscriber('/demo/epoch',Float64,lambda m:epochs.append(m.data)),rospy.Subscriber('/tracked_object/position',PointStamped,tracked),rospy.Subscriber('/youbot/scan_front',LaserScan,lambda m:scan_stamps.append(m.header.stamp.to_sec())),rospy.Subscriber('/youbot/joint_states',JointState,lambda m:joint_stamps.append(m.header.stamp.to_sec())),rospy.Subscriber('/youbot/odom',Odometry,lambda m:odom_stamps.append(m.header.stamp.to_sec()))]
 h.start(['roslaunch','youbot_training','space_time_planning.launch','gui:=false','rviz:=false','prediction_method:='+method,'tracking_source:='+source,'execute:='+str(execute).lower(),'prediction_horizon:=22.0','planning_horizon:=16.0'])
 deadline=time.monotonic()+80
 while time.monotonic()<deadline:
  if execute and 'complete' in status: break
  if not execute and paths.get('timed') and samples and samples[-1][0] >= paths['timed'].poses[-1].header.stamp.to_sec(): break
  if 'aborted' in status: break
  time.sleep(.2)
 result['status']=sorted(set(status)); result['actual_min_center_distance']=min((s[-1] for s in samples),default=None)
 assert samples and positions and epochs,'missing simulation data'
 result['tracking_position_rmse']=math.sqrt(sum((s[1]-s[3])**2+(s[2]-s[4])**2 for s in positions)/len(positions))
 assert 'timed' in paths and 'static' in paths,'no planned paths'
 path=paths['timed']; epoch=epochs[0]; result['epoch']=epoch
 def coords(m): return [[p.header.stamp.to_sec(),p.pose.position.x,p.pose.position.y] for p in m.poses]
 result['timed_path']=coords(path); result['static_path']=coords(paths['static'])
 result['wait_actions']=sum(math.hypot(a[1]-b[1],a[2]-b[2])<1e-6 for a,b in zip(result['timed_path'],result['timed_path'][1:]))
 # Сопоставление безопасности с реально измеренной траекторией Gazebo.
 import bisect
 truth_samples=sorted({s[0]:(s[3],s[4]) for s in samples}.items())
 times=[s[0] for s in truth_samples]
 def truth(t):
  i=bisect.bisect_left(times,t)
  if i==0: return truth_samples[0][1]
  if i>=len(times): return truth_samples[-1][1]
  a,b=truth_samples[i-1:i+1]
  f=(t-a[0])/(b[0]-a[0])
  return tuple(x+f*(y-x) for x,y in zip(a[1],b[1]))
 def separation(route):
  minimum=float('inf')
  for a,b in zip(route,route[1:]):
   assert b[0]>a[0]
   n=max(1,math.ceil((b[0]-a[0])/.005))
   for i in range(n+1):
    f=i/n; t=a[0]+f*(b[0]-a[0]); x=a[1]+f*(b[1]-a[1]); y=a[2]+f*(b[2]-a[2]); ox,oy=truth(t)
    minimum=min(minimum,math.hypot(x-ox,y-oy))
  return minimum
 timed=result['timed_path']; static=result['static_path']; start=timed[0][0]
 static[0][0]=start
 for a,b in zip(static,static[1:]): b[0]=a[0]+math.hypot(a[1]-b[1],a[2]-b[2])/.5
 result['timed_min_predicted_separation']=separation(timed)
 result['static_min_predicted_separation']=separation(static)
 for name,stamps in [('scan',scan_stamps),('joint_states',joint_stamps),('odom',odom_stamps)]:
  result[name+'_hz']=(len(stamps)-1)/(stamps[-1]-stamps[0]) if len(stamps)>1 else None
 result['nodes']=subprocess.check_output(['rosnode','list'],text=True)
 result['topics']=subprocess.check_output(['rostopic','list'],text=True)
 assert result['timed_min_predicted_separation']>.65,result
 if execute:
  assert 'complete' in status,result['status']
  assert result['actual_min_center_distance']>.65
  assert result['static_min_predicted_separation']<.65
 else:
  assert result['tracking_position_rmse']<.15, f"LiDAR RMSE {result['tracking_position_rmse']:.3f} m exceeds 0.15 m"
 result['passed']=True
 print(json.dumps({k:v for k,v in result.items() if k not in ['timed_path','static_path','nodes','topics']},indent=2),flush=True)
except Exception as e:
 result['passed']=False; result['error']=repr(e)
 print('FAILED',str(e),flush=True)
finally:
 out=Path(os.environ.get("YOUBOT_VALIDATION_DIR", Path(__file__).resolve().parents[1]/'validation'))
 (out/('integration_'+method+'_'+source+'.json')).write_text(json.dumps(result,indent=2))
 h.close()
if not result.get('passed'): raise SystemExit(1)
