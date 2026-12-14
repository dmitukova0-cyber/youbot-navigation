#!/usr/bin/env python3
"""Независимый шлюз команд; запускать на onboard-компьютере отдельным процессом."""
import argparse
import math
import threading
import time


def allowed(command_age, scan_age, odom_age, nearest, timeout, stop_distance):
    """Чистая проверка для испытаний без ROS и без движения."""
    return all(math.isfinite(v) and 0 <= v <= timeout for v in (command_age,scan_age,odom_age)) and nearest is not None and nearest >= stop_distance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true', required=True)
    p.add_argument('--driver-timeout-confirmed', action='store_true', required=True, help='Подтверждён timeout драйвера при прекращении cmd_vel')
    for key in ('cmd-topic','scan-topic','odom-topic','base-frame'): p.add_argument('--'+key,required=True)
    p.add_argument('--request-topic',default='/real_test/velocity_request')
    for key,val in [('timeout',.35),('max-speed',.08),('max-angular',.15),('stop-distance',.55)]: p.add_argument('--'+key,type=float,default=val)
    a=p.parse_args()
    if any(not math.isfinite(v) or v<=0 for v in (a.timeout,a.max_speed,a.max_angular,a.stop_distance)): p.error('positive finite limits required')
    if a.cmd_topic == a.request_topic: p.error('input and output must differ')
    import rospy
    from geometry_msgs.msg import Twist, TwistStamped
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Odometry
    rospy.init_node('real_velocity_watchdog')
    if rospy.get_param('/use_sim_time',False): raise RuntimeError('wall ROS time required')
    state={}; lock=threading.Lock()
    def store(k,m):
        with lock: state[k]=(m,time.monotonic())
    rospy.Subscriber(a.request_topic,TwistStamped,lambda m:store('command',m),queue_size=1)
    rospy.Subscriber(a.scan_topic,LaserScan,lambda m:store('scan',m),queue_size=1)
    rospy.Subscriber(a.odom_topic,Odometry,lambda m:store('odom',m),queue_size=1)
    pub=rospy.Publisher(a.cmd_topic,Twist,queue_size=1)
    rospy.on_shutdown(lambda:pub.publish(Twist()))
    try:
        while not rospy.is_shutdown():
            output=Twist()
            with lock: snap=dict(state)
            if all(k in snap for k in ('command','scan','odom')):
                now=rospy.Time.now().to_sec(); mono=time.monotonic()
                ages=[max(now-snap[k][0].header.stamp.to_sec(),mono-snap[k][1]) if 0<snap[k][0].header.stamp.to_sec()<=now else math.inf for k in ('command','scan','odom')]
                s=snap['scan'][0]; valid=[r for r in s.ranges if math.isfinite(r) and s.range_min<=r<=s.range_max]
                c=snap['command'][0].twist
                pose=snap['odom'][0].pose.pose
                values=(c.linear.x,c.linear.y,c.linear.z,c.angular.x,c.angular.y,c.angular.z,pose.position.x,pose.position.y,pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w)
                if allowed(*ages,min(valid) if valid else None,a.timeout,a.stop_distance) and all(math.isfinite(v) for v in values) and snap['command'][0].header.frame_id==a.base_frame and snap['odom'][0].child_frame_id==a.base_frame:
                    speed=math.hypot(c.linear.x,c.linear.y); scale=min(1.,a.max_speed/speed) if speed else 1.
                    output.linear.x=c.linear.x*scale; output.linear.y=c.linear.y*scale
                    output.angular.z=max(-a.max_angular,min(a.max_angular,c.angular.z))
            pub.publish(output)
            time.sleep(.025)  # Не зависит от /clock и потока вычисления планировщика.
    finally: pub.publish(Twist())
if __name__=='__main__': main()
