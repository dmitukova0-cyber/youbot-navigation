#!/usr/bin/env python3
import math
import rospy
import tf2_geometry_msgs
import tf2_ros
from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped
from nav_msgs.msg import Path
from youbot_training.prediction import KalmanCV

class KalmanPredictor:
    def __init__(self):
        rospy.init_node("kalman_predictor")
        self.frame = rospy.get_param("~fixed_frame", "youbot/odom").lstrip("/")
        self.horizon = float(rospy.get_param("~prediction_horizon",3.0))
        self.step = float(rospy.get_param("~prediction_step",.2))
        self.q = float(rospy.get_param("~process_noise",.1))
        self.r = float(rospy.get_param("~measurement_noise",.0025))
        self.max_gap = float(rospy.get_param("~max_measurement_gap",1.0))
        if not self.frame or not all(math.isfinite(v) and v > 0 for v in (self.horizon,self.step,self.max_gap)):
            raise ValueError("finite positive horizon, step, gap and fixed frame required")
        self.filter = KalmanCV(self.q,self.r)
        self.stamp = None
        self.last_clock = None
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer)
        self.position_pub = rospy.Publisher("/prediction/kalman/position",PointStamped,queue_size=10)
        self.velocity_pub = rospy.Publisher("/prediction/kalman/velocity",TwistStamped,queue_size=10)
        self.path_pub = rospy.Publisher("/prediction/kalman/path",Path,queue_size=10)
        rospy.Subscriber(rospy.get_param("~input_topic","/tracked_object/position"),PointStamped,self.callback,queue_size=10)

    def callback(self,m):
        if not m.header.frame_id or m.header.stamp == rospy.Time(): return
        now=rospy.Time.now()
        if self.last_clock is not None and now < self.last_clock:
            self.filter=KalmanCV(self.q,self.r)
            self.stamp=None
        self.last_clock=now
        try:
            if m.header.frame_id.lstrip("/") != self.frame:
                m=self.buffer.transform(m,self.frame,rospy.Duration(.1))
        except (tf2_ros.LookupException,tf2_ros.ConnectivityException,tf2_ros.ExtrapolationException) as e:
            rospy.logwarn_throttle(2.,str(e))
            return
        if not all(math.isfinite(v) for v in (m.point.x,m.point.y,m.point.z)): return
        dt=None if self.stamp is None else (m.header.stamp-self.stamp).to_sec()
        if dt is not None and dt <= 1e-4: return
        if dt is not None and dt > self.max_gap:
            self.filter=KalmanCV(self.q,self.r)
        state=self.filter.update([m.point.x,m.point.y],dt)
        self.stamp=m.header.stamp
        pos=PointStamped()
        pos.header.stamp=self.stamp
        pos.header.frame_id=self.frame
        pos.point.x,pos.point.y=state[:2]
        self.position_pub.publish(pos)
        vel=TwistStamped()
        vel.header=pos.header
        vel.twist.linear.x,vel.twist.linear.y=state[2:]
        self.velocity_pub.publish(vel)
        path=Path()
        path.header=pos.header
        times=[i*self.step for i in range(int(self.horizon/self.step)+1)]
        if self.horizon-times[-1]>1e-9: times.append(self.horizon)
        for t in times:
            p=PoseStamped()
            p.header.frame_id=self.frame
            p.header.stamp=self.stamp+rospy.Duration(t)
            p.pose.position.x=state[0]+state[2]*t
            p.pose.position.y=state[1]+state[3]*t
            p.pose.orientation.w=1.
            path.poses.append(p)
        self.path_pub.publish(path)

if __name__ == "__main__":
    KalmanPredictor()
    rospy.spin()
