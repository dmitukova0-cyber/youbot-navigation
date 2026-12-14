"""Ручная интеграционная проверка на изолированном localhost ROS master.
Запускать отдельным процессом после source /opt/ros/noetic/setup.bash.
Не подключается к роботу; тестовые датчики синтетические; только dry-run.
"""
import os,sys,subprocess,time,socket,xmlrpc.client,json,tempfile
from pathlib import Path
os.environ['ROS_HOME']=tempfile.mkdtemp(prefix='real_tests_ros_')
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
os.environ['ROS_MASTER_URI']='http://127.0.0.1:'+str(port)
os.environ['ROS_IP']='127.0.0.1'
master=subprocess.Popen(['roscore','-p',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try: xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI']).getUri('test'); break
        except OSError: time.sleep(.1)
    import rospy
    from nav_msgs.msg import OccupancyGrid,Odometry
    from sensor_msgs.msg import LaserScan
    from geometry_msgs.msg import TransformStamped,PointStamped
    import tf2_ros
    rospy.init_node('isolated_real_tests_validation')
    root=Path(tempfile.mkdtemp(prefix='real_tests_no_motion_'))
    common=['--goal','1.3','1.05','--base-frame','base_link','--scan-topic','/validation/scan','--odom-topic','/validation/odom','--map-topic','/validation/map','--scenario','VALIDATION_SYNTHETIC','--duration','3','--output',str(root)]
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    missing=subprocess.run([sys.executable,str(scripts/'real_astar_test.py')]+common,timeout=15,capture_output=True,text=True)
    run=next(root.glob('astar_*')); assert json.loads((run/'summary.json').read_text())['state']=='timeout',missing.stderr
    mp=rospy.Publisher('/validation/map',OccupancyGrid,queue_size=1,latch=True)
    op=rospy.Publisher('/validation/odom',Odometry,queue_size=1)
    sp=rospy.Publisher('/validation/scan',LaserScan,queue_size=1)
    tp=rospy.Publisher('/tracked_object/position',PointStamped,queue_size=1)
    broadcaster=tf2_ros.StaticTransformBroadcaster(); transform=TransformStamped(); transform.header.stamp=rospy.Time.now(); transform.header.frame_id='odom'; transform.child_frame_id='laser'; transform.transform.rotation.w=1.; broadcaster.sendTransform(transform)
    m=OccupancyGrid();m.header.frame_id='odom';m.info.width=m.info.height=40;m.info.resolution=.1;m.info.origin.orientation.w=1.;m.data=[0]*1600;mp.publish(m)
    for name in ['real_astar_test.py','real_astar_kalman_test.py']:
        p=subprocess.Popen([sys.executable,str(scripts/name)]+common,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        while p.poll() is None:
            o=Odometry();o.header.stamp=rospy.Time.now();o.header.frame_id='odom';o.child_frame_id='base_link';o.pose.pose.orientation.w=1.;o.pose.pose.position.x=1.05;o.pose.pose.position.y=1.05;op.publish(o)
            s=LaserScan();s.header.stamp=o.header.stamp;s.header.frame_id='laser';s.range_min=.05;s.range_max=10.;s.angle_min=-.5;s.angle_increment=.1;s.ranges=[3.]*11;sp.publish(s)
            t=PointStamped();t.header=o.header;t.point.x=3.;t.point.y=3.;tp.publish(t)
            time.sleep(.04)
        out,err=p.communicate(); assert p.returncode==0,(out,err)
        current=Path(out.strip().splitlines()[-1]); summary=json.loads((current/'summary.json').read_text()); assert summary['planning_count']>0,(summary,err)
        import csv
        with (current/'data.csv').open() as f: rows=list(csv.DictReader(f))
        assert rows and all(r['cmd_vx']=='' for r in rows),(summary,err)
        pubs=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI']).getSystemState('validation')[2][0]
        assert not any(topic=='/real_test/velocity_request' for topic,_ in pubs),pubs
        print(name,summary['state'],'plans',summary['planning_count'],'rows',len(rows),'NO command publisher')
    print('missing-input dry-run passed; artifacts:',root)
finally:
    master.terminate()
    try: master.wait(timeout=10)
    except subprocess.TimeoutExpired: master.kill();master.wait()
