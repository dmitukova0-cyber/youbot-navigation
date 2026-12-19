#!/usr/bin/env python3
"""Integration check using synthetic topics on an isolated localhost master, no robot."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def main():
    port=int(os.environ.get('YOUBOT_ROS_TEST_PORT','11339'))
    s=socket.socket()
    if s.connect_ex(('127.0.0.1',port))==0: raise RuntimeError('test port already in use')
    s.close()
    os.environ.update(ROS_MASTER_URI='http://127.0.0.1:'+str(port),ROS_HOSTNAME='127.0.0.1',ROS_HOME='/tmp/youbot_watchdog_test',ROS_LOG_DIR='/tmp/youbot_watchdog_test/log')
    os.environ.pop('ROS_IP',None)
    core=subprocess.Popen(['roscore','-p',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,start_new_session=True)
    guard=None
    try:
        import rosgraph
        master=rosgraph.Master('/watchdog_contract_test')
        for i in range(100):
            try: master.getPid(); break
            except Exception: time.sleep(.1)
        import rospy
        from nav_msgs.msg import Odometry
        from geometry_msgs.msg import TwistStamped,Twist
        from std_msgs.msg import Bool
        rospy.init_node('watchdog_contract_test',disable_signals=True)
        prefix='/synthetic_watchdog_test'
        odom=rospy.Publisher(prefix+'/odom',Odometry,queue_size=1)
        request=rospy.Publisher(prefix+'/request',TwistStamped,queue_size=1)
        safety=rospy.Publisher(prefix+'/safety',Bool,queue_size=1)
        received=[]
        sub=rospy.Subscriber(prefix+'/cmd',Twist,lambda m:received.append((time.monotonic(),m.linear.x)),queue_size=100)
        command=[sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/experiment_watchdog.py'),'--execute','--mode','real','--real-safety-confirmed','--odom-topic',prefix+'/odom','--cmd-topic',prefix+'/cmd','--frame','odom','--base-frame','base_link','--request-topic',prefix+'/request','--safety-topic',prefix+'/safety','--timeout','.25','--max-speed','.08','--margin','.5','--bounds','-2','-2','2','2']
        guard=subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+15
        while not all(topic.get_num_connections() for topic in (odom,request,safety,sub)):
            if guard.poll() is not None or time.monotonic() >= deadline:
                raise AssertionError('watchdog topics did not connect')
            time.sleep(.05)
        def phase(duration,send_request=True,clear=True,send_odom=True):
            received.clear()
            start=time.monotonic()
            observe_after=start+duration-.15
            deadline=start+duration+2.
            while True:
                if send_odom:
                    m=Odometry(); m.header.stamp=rospy.Time.now(); m.header.frame_id='odom'; m.child_frame_id='base_link'; m.pose.pose.orientation.w=1.; odom.publish(m)
                if send_request:
                    m=TwistStamped(); m.header.stamp=rospy.Time.now(); m.header.frame_id='base_link'; m.twist.linear.x=.3; request.publish(m)
                safety.publish(Bool(clear))
                time.sleep(.025)
                if guard.poll() is not None:
                    raise AssertionError('watchdog exited')
                now=time.monotonic()
                values=[v for t,v in received if t>observe_after]
                if now>=start+duration and len(values)>=3:
                    return values
                if now>=deadline:
                    raise AssertionError('insufficient watchdog output after settling')
        assert all(abs(v-.08)<1e-9 for v in phase(.7)), 'speed limiting'
        assert all(v==0 for v in phase(.7,send_request=False)), 'expired command must stop'
        assert all(abs(v-.08)<1e-9 for v in phase(.5)), 'fresh request resumes'
        assert all(v==0 for v in phase(.5,clear=False)), 'revoked safety must stop'
        assert all(v==0 for v in phase(.7,send_odom=False)), 'expired odometry must stop'
        assert all(abs(v-.08)<1e-9 for v in phase(.5)), 'fresh odometry resumes'
        extra=rospy.Publisher(prefix+'/cmd',Twist,queue_size=1)
        assert all(v==0 for v in phase(.5)), 'competing command publisher must stop'
        extra.unregister()
        assert all(v==0 for v in phase(.5)), 'publisher conflict must remain latched'
        print('PASS: speed limit; request timeout; odometry timeout; safety revoke; competing publisher latch. Synthetic topics only.')
    finally:
        if guard is not None:
            guard.terminate(); guard.wait(timeout=5)
        os.killpg(core.pid,signal.SIGINT); core.wait(timeout=10)

if __name__=='__main__': main()
