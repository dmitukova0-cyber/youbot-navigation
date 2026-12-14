#!/usr/bin/env python3
"""Holonomic timed-path execution; stop on stale input or tracking divergence."""
import math,threading
import rospy,tf
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path,Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from youbot_training.planning import Trajectory,segment_safe
class TimedFollower:
    def __init__(self):
        rospy.init_node('timed_path_follower')
        self.path=self.odom=self.prediction=self.scan=None; self.aborted=False
        self.lock=threading.RLock()
        self.method=rospy.get_param('~prediction_method','kalman')
        self.face_object=bool(rospy.get_param('~face_tracked_object',False))
        self.max_speed=float(rospy.get_param('~max_speed',.65))
        self.max_error=float(rospy.get_param('~max_tracking_error',.18))
        self.age=float(rospy.get_param('~max_input_age',.5))
        self.radius=float(rospy.get_param('~combined_radius',.7))
        self.pub=rospy.Publisher('/youbot/cmd_vel',Twist,queue_size=1)
        self.status=rospy.Publisher('/planner/execution_status',String,queue_size=1,latch=True)
        rospy.Subscriber('/planner/path',Path,self.set_path)
        rospy.Subscriber('/youbot/odom',Odometry,lambda m:self.store('odom',m))
        rospy.Subscriber('/youbot/scan_front',LaserScan,lambda m:self.store('scan',m))
        rospy.Subscriber('/prediction/'+self.method+'/path',Path,lambda m:self.store('prediction',m))
        rospy.on_shutdown(lambda:self.pub.publish(Twist()))
        rospy.Timer(rospy.Duration(.025),self.tick)
    def store(self,key,m):
        with self.lock: setattr(self,key,m)
    def set_path(self,m):
        with self.lock:
            self.path=m; self.aborted=False
    def stop(self,reason,abort=False):
        self.pub.publish(Twist()); self.status.publish(String(reason))
        if abort: self.aborted=True
    def tick(self,event):
        with self.lock: p,o,pred,s=self.path,self.odom,self.prediction,self.scan
        if self.aborted: self.stop('aborted'); return
        if p is None or not p.poses: self.stop('waiting_for_path'); return
        if o is None or pred is None or s is None: self.stop('missing_input',True); return
        now=rospy.Time.now(); t=now.to_sec()
        if any(not 0<=(now-m.header.stamp).to_sec()<=self.age for m in (o,pred,s)):
            self.stop('stale_input',True); return
        if o.header.frame_id!=p.header.frame_id or pred.header.frame_id!=p.header.frame_id:
            self.stop('frame_mismatch',True); return
        try:
            route=Trajectory([(v.header.stamp.to_sec(),v.pose.position.x,v.pose.position.y) for v in p.poses])
            obstacle=Trajectory([(v.header.stamp.to_sec(),v.pose.position.x,v.pose.position.y) for v in pred.poses])
            if t<route.start: self.stop('waiting_for_start'); return
            if t>=route.end:
                goal=route.at(route.end)
                if math.hypot(o.pose.pose.position.x-goal[0],o.pose.pose.position.y-goal[1])<=self.max_error: self.stop('complete')
                else: self.stop('late_at_goal',True)
                return
            target=route.at(t); look=route.at(min(route.end,t+.05))
            xy=(o.pose.pose.position.x,o.pose.pose.position.y)
            err=math.hypot(target[0]-xy[0],target[1]-xy[1])
            if err>self.max_error: self.stop('tracking_error',True); return
            future=min(t+.5,route.end)
            # Validate the next segment against fresh prediction; fail closed.
            checks=[(t,*xy)]+[v for v in route.samples if t<v[0]<future]+[(future,*route.at(future))]
            if not all(segment_safe(a[1:],b[1:],a[0],b[0],[obstacle],self.radius) for a,b in zip(checks,checks[1:])):
                self.stop('changed_prediction',True); return
            if any(math.isfinite(r) and s.range_min<=r<.3 for r in s.ranges):
                self.stop('lidar_emergency_stop',True); return
            span=min(.05,route.end-t)
            vx=(look[0]-target[0])/span+2.*(target[0]-xy[0])
            vy=(look[1]-target[1])/span+2.*(target[1]-xy[1])
            speed=math.hypot(vx,vy)
            if speed>self.max_speed: vx*=self.max_speed/speed; vy*=self.max_speed/speed
            q=o.pose.pose.orientation; yaw=tf.transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])[2]
            cmd=Twist(); cmd.linear.x=math.cos(yaw)*vx+math.sin(yaw)*vy; cmd.linear.y=-math.sin(yaw)*vx+math.cos(yaw)*vy
            if self.face_object:
                ox,oy=obstacle.at(t)
                bearing=math.atan2(oy-xy[1],ox-xy[0])
                yaw_error=math.atan2(math.sin(bearing-yaw),math.cos(bearing-yaw))
                cmd.angular.z=max(-.8,min(.8,2.*yaw_error))
            self.pub.publish(cmd); self.status.publish(String('executing'))
        except ValueError as e: self.stop(str(e),True)
if __name__=='__main__':
    TimedFollower(); rospy.spin()
