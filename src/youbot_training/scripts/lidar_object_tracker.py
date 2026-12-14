#!/usr/bin/env python3
"""Single known-size box in a configured ROI, from LaserScan only.
This is a restricted demonstration detector, not general object recognition.
"""
import math
import rospy,tf2_ros,tf2_geometry_msgs
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import LaserScan
class LidarTracker:
    def __init__(self):
        rospy.init_node('lidar_object_tracker')
        self.frame=rospy.get_param('~fixed_frame','youbot/odom')
        self.roi=rospy.get_param('~roi',[1.5,2.5,-2.1,2.1])
        self.size=float(rospy.get_param('~object_size',.4))
        self.buffer=tf2_ros.Buffer(); self.listener=tf2_ros.TransformListener(self.buffer)
        self.pub=rospy.Publisher('/tracked_object/position',PointStamped,queue_size=10)
        rospy.Subscriber('/youbot/scan_front',LaserScan,self.callback,queue_size=1)
    def callback(self,m):
        if m.header.stamp==rospy.Time(): return
        try: transform=self.buffer.lookup_transform(self.frame,m.header.frame_id,m.header.stamp,rospy.Duration(.1))
        except (tf2_ros.LookupException,tf2_ros.ConnectivityException,tf2_ros.ExtrapolationException): return
        clusters=[]; cluster=[]; prev=None
        for i,r in enumerate(m.ranges):
            if not math.isfinite(r) or not m.range_min<=r<=m.range_max:
                if cluster: clusters.append(cluster)
                cluster=[]; prev=None; continue
            point=PointStamped(); point.header=m.header
            angle=m.angle_min+i*m.angle_increment; point.point.x=r*math.cos(angle); point.point.y=r*math.sin(angle)
            p=tf2_geometry_msgs.do_transform_point(point,transform).point
            if not (self.roi[0]<=p.x<=self.roi[1] and self.roi[2]<=p.y<=self.roi[3]):
                if cluster: clusters.append(cluster)
                cluster=[]; prev=None; continue
            if prev is not None and math.hypot(p.x-prev[0],p.y-prev[1])>.15:
                clusters.append(cluster); cluster=[]
            cluster.append((p.x,p.y)); prev=(p.x,p.y)
        if cluster: clusters.append(cluster)
        clusters=[c for c in clusters if len(c)>=3]
        if not clusters: return
        c=max(clusters,key=len); xs,ys=zip(*c)
        if max(xs)-min(xs)>self.size+.1 or max(ys)-min(ys)>self.size+.1: return
        sensor=transform.transform.translation
        def center(values,origin):
            lo,hi=min(values),max(values); mid=(lo+hi)/2
            return mid+math.copysign(max(0.,self.size-(hi-lo))/2,mid-origin)
        out=PointStamped(); out.header.stamp=m.header.stamp; out.header.frame_id=self.frame
        out.point.x=center(xs,sensor.x); out.point.y=center(ys,sensor.y)
        self.pub.publish(out)
if __name__=='__main__':
    LidarTracker(); rospy.spin()
