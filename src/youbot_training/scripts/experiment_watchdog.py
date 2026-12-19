#!/usr/bin/env python3
"""Independent wall-clock command gate. Real mode requires a live external safety heartbeat."""
import argparse
import math
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--real-safety-confirmed',action='store_true')
    for key in ['mode','odom-topic','cmd-topic','frame','base-frame','request-topic','safety-topic']:
        p.add_argument('--'+key,required=True)
    p.add_argument('--timeout',type=float,required=True)
    p.add_argument('--max-speed',type=float,required=True)
    p.add_argument('--max-rotation-speed',type=float,default=0.)
    p.add_argument('--margin',type=float,required=True)
    p.add_argument('--bounds',nargs=4,type=float,required=True)
    a=p.parse_args()
    if a.mode not in ('real','gazebo') or not all(math.isfinite(v) and v>0 for v in [a.timeout,a.max_speed,a.margin]): p.error('invalid safety limits')
    if (not math.isfinite(a.max_rotation_speed) or not 0. <= a.max_rotation_speed <= .65
            or (a.mode=='real' and a.max_rotation_speed)):
        p.error('rotation is limited to Gazebo scanning')
    if a.cmd_topic==a.request_topic: p.error('command/request topics must differ')
    if a.mode=='real' and (not a.real_safety_confirmed or a.max_speed>.08): p.error('real safety confirmation and speed <= 0.08 required')
    import rospy
    import rosgraph
    from geometry_msgs.msg import Twist,TwistStamped
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool
    rospy.init_node('experiment_watchdog')
    if bool(rospy.get_param('/use_sim_time',False))!=(a.mode=='gazebo'): raise RuntimeError('time mode mismatch')
    state={}

    def store(k,m): state[k]=(m,time.monotonic())
    subs=[rospy.Subscriber(a.request_topic,TwistStamped,lambda m:store('request',m),queue_size=1),rospy.Subscriber(a.odom_topic,Odometry,lambda m:store('odom',m),queue_size=1),rospy.Subscriber(a.safety_topic,Bool,lambda m:store('safety',m),queue_size=1)]
    master=rosgraph.Master(rospy.get_name())

    def exclusive():
        pubs = master.getSystemState()[0]
        table = dict(pubs)

        return (
            table.get(a.cmd_topic, []) == [rospy.get_name()]
            and len(table.get(a.request_topic, [])) == 1
        )
        
    pub = rospy.Publisher(a.cmd_topic,Twist,queue_size=1)
    rospy.on_shutdown(lambda:pub.publish(Twist()))
    fault=False
    try:
        while not rospy.is_shutdown():
            out=Twist(); snap=dict(state); now=rospy.Time.now().to_sec(); mono=time.monotonic()
            try:
                if not exclusive(): fault=True
            except Exception: fault=True
            ok=not fault and all(k in snap for k in ('request','odom'))
            if ok:

                for k in ('request', 'odom'):
                    m, received = snap[k]
                    stamp = m.header.stamp.to_sec()

                    future_tolerance = (
                        0.05
                        if a.mode == 'gazebo' and k == 'odom'
                        else 0.02
                    )

                    ok = ok and (
                        0 < stamp <= now + future_tolerance
                        and now - stamp <= a.timeout
                        and mono - received <= a.timeout
                    )

                req=snap['request'][0]; od=snap['odom'][0]; pos=od.pose.pose.position; q=od.pose.pose.orientation; c=req.twist
                values=[pos.x,pos.y,q.x,q.y,q.z,q.w,c.linear.x,c.linear.y,c.linear.z,c.angular.x,c.angular.y,c.angular.z]
                ok=ok and all(math.isfinite(v) for v in values) and abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)<.01
                ok=ok and od.header.frame_id.lstrip('/')==a.frame and od.child_frame_id.lstrip('/')==req.header.frame_id==a.base_frame
                xmin,ymin,xmax,ymax=a.bounds
                ok=ok and xmin+a.margin<pos.x<xmax-a.margin and ymin+a.margin<pos.y<ymax-a.margin
                if a.mode=='real':
                    ok=ok and 'safety' in snap and snap['safety'][0].data and mono-snap['safety'][1]<=a.timeout
                if ok:
                    speed=math.hypot(c.linear.x,c.linear.y); scale=min(1.,a.max_speed/speed) if speed else 1.
                    out.linear.x=c.linear.x*scale; out.linear.y=c.linear.y*scale
                    if speed <= 1e-8:
                        out.angular.z=max(-a.max_rotation_speed,min(a.max_rotation_speed,c.angular.z))
            pub.publish(out)
            if fault: rospy.logerr_throttle(2.,'Watchdog latched: conflicting/missing command publishers or ROS master unavailable')
            time.sleep(.025)
    finally: pub.publish(Twist())

if __name__=='__main__': main()
