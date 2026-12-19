#!/usr/bin/env python3
import math, threading
import rospy, tf
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid,Odometry,Path
from youbot_training.planning import Grid,Trajectory,space_time_astar
class SpaceTimePlanner:
    def __init__(self):
        rospy.init_node("space_time_astar")
        self.map=self.odom=self.goal=self.prediction=None
        self.pending=False; self.lock=threading.RLock()
        self.method=rospy.get_param("~prediction_method","kalman")
        if self.method not in ('linear','kalman','potential'): raise ValueError('prediction_method must be linear, kalman or potential')
        self.dt=float(rospy.get_param('~planning_time_step',.2))
        self.speed=float(rospy.get_param('~robot_speed',.5))
        self.radius=float(rospy.get_param('~robot_radius',.35))
        self.obj_radius=float(rospy.get_param('~dynamic_obstacle_radius',.3))
        self.margin=float(rospy.get_param('~safety_margin',.1))
        self.horizon=float(rospy.get_param('~planning_horizon',12.))
        self.age=float(rospy.get_param('~max_prediction_age',.5))
        self.lead=float(rospy.get_param('~planning_lead_time',.3))
        if not all(math.isfinite(v) and v>0 for v in (self.dt,self.speed,self.radius,self.obj_radius,self.horizon,self.age,self.lead)) or not math.isfinite(self.margin) or self.margin<0:
            raise ValueError("invalid planning parameters")
        self.pub=rospy.Publisher('/planner/path',Path,queue_size=1,latch=True)
        rospy.Subscriber('/map',OccupancyGrid,lambda m:self.store('map',m))
        rospy.Subscriber('/youbot/odom',Odometry,lambda m:self.store('odom',m))
        rospy.Subscriber('/move_base_simple/goal',PoseStamped,self.set_goal)
        rospy.Subscriber(rospy.get_param('~prediction_topic','/prediction/'+self.method+'/path'),Path,lambda m:self.store('prediction',m))
        rospy.Timer(rospy.Duration(.2),self.plan,reset=True)
    def store(self,key,m):
        with self.lock: setattr(self,key,m)
    def set_goal(self,m):
        with self.lock: self.goal=m; self.pending=True
    def plan(self,event):
        with self.lock:
            if not self.pending: return
            m,o,g,p=self.map,self.odom,self.goal,self.prediction
        if any(v is None for v in (m,o,g,p)):
            # Новый запрос без полного набора входов приостанавливает движение.
            self.pub.publish(Path())
            return
        now=rospy.Time.now(); path=Path(); path.header.frame_id=m.header.frame_id
        path.header.stamp=now+rospy.Duration(self.lead)
        try:
            if any(v.header.frame_id!=m.header.frame_id for v in (o,g,p)): raise ValueError('input frame mismatch')
            if not 0<=(now-p.header.stamp).to_sec()<=self.age: raise ValueError('prediction is stale or from future')
            if not 0<=(now-o.header.stamp).to_sec()<=self.age: raise ValueError('odometry is stale')
            if any(s.header.frame_id!=p.header.frame_id for s in p.poses): raise ValueError('prediction pose frame mismatch')
            q=m.info.origin.orientation
            roll,pitch,yaw=tf.transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])
            if abs(roll)+abs(pitch)>1e-6: raise ValueError('map must be planar')
            grid=Grid(m.info.width,m.info.height,m.info.resolution,m.data,(m.info.origin.position.x,m.info.origin.position.y),yaw,self.radius+math.sqrt(2)*m.info.resolution/2)
            traj=Trajectory([(s.header.stamp.to_sec(),s.pose.position.x,s.pose.position.y) for s in p.poses])
            if not traj.start <= path.header.stamp.to_sec() < traj.end:
                raise ValueError('prediction does not cover planning departure')
            cells=space_time_astar(grid,grid.cell(o.pose.pose.position.x,o.pose.pose.position.y),grid.cell(g.pose.position.x,g.pose.position.y),[traj],path.header.stamp.to_sec(),self.dt,self.speed,self.horizon,self.radius+self.obj_radius+self.margin+grid.res/math.sqrt(2))
            if rospy.Time.now()>=path.header.stamp: raise ValueError('planning exceeded lead time; increase planning_lead_time')
            for x,y,k in cells:
                pose=PoseStamped(); pose.header.frame_id=path.header.frame_id
                pose.header.stamp=path.header.stamp+rospy.Duration(k*self.dt)
                pose.pose.position.x,pose.pose.position.y=grid.world((x,y)); pose.pose.orientation.w=1.
                path.poses.append(pose)
            if cells:
                with self.lock:
                    if self.goal is g: self.pending=False
                rospy.loginfo('Space-Time A*: %d waypoints, duration %.2f',len(cells),cells[-1][2]*self.dt)
            else: rospy.logwarn_throttle(2.,'No safe path within prediction coverage')
        except ValueError as e: rospy.logwarn_throttle(2.,str(e))
        with self.lock:
            if self.goal is not g: return
        self.pub.publish(path)
if __name__=='__main__':
    SpaceTimePlanner(); rospy.spin()
