#!/usr/bin/env python3
"""Gazebo fixtures and explicitly synthetic seeded noisy position measurements."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import random
import rospy
from geometry_msgs.msg import Pose, PointStamped
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SpawnModel
from nav_msgs.msg import OccupancyGrid
from experiment_common import arguments, make_grid
from crossing_demo import box_sdf


def main():
    import sys
    # The launch supplies --experiment separately from the experiment CLI.
    index=sys.argv.index('--experiment'); number=int(sys.argv[index+1]); del sys.argv[index:index+2]
    a=arguments(number); rospy.init_node('experiment_scene')
    if a.mode!='gazebo' or not rospy.get_param('/use_sim_time',False): raise RuntimeError('Gazebo only')
    rng=random.Random(a.seed)
    measurement=rospy.Publisher(a.tracking_topic,PointStamped,queue_size=10)
    def noisy(msg):
        out=PointStamped(); out.header=msg.header
        out.point.x=msg.point.x+rng.gauss(0,a.noise_std); out.point.y=msg.point.y+rng.gauss(0,a.noise_std)
        measurement.publish(out)
    sub=rospy.Subscriber('/experiment/truth',PointStamped,noisy,queue_size=100)
    rospy.wait_for_service('/gazebo/spawn_sdf_model',timeout=30)
    spawn=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel)
    def create(name,x,y,sx,sy,sz,color):
        pose=Pose(); pose.position.x=x; pose.position.y=y; pose.position.z=sz/2; pose.orientation.w=1.
        result=spawn(name,box_sdf(name,sx,sy,sz,color,True),'',pose,'world')
        if not result.success: raise RuntimeError(result.status_message)
    grid,data=make_grid(a)
    pub=rospy.Publisher('/map',OccupancyGrid,queue_size=1,latch=True)
    msg=OccupancyGrid(); msg.header.frame_id=a.frame; msg.header.stamp=rospy.Time.now(); msg.info.resolution=grid.res; msg.info.width=grid.width; msg.info.height=grid.height; msg.info.origin.position.x=grid.origin[0]; msg.info.origin.position.y=grid.origin[1]; msg.info.origin.orientation.w=1.; msg.data=data; pub.publish(msg)
    # Thin visual floor defines the known test area without perimeter collisions.
    xmin,ymin,xmax,ymax=a.bounds
    create('experiment_floor',(xmin+xmax)/2,(ymin+ymax)/2,xmax-xmin,ymax-ymin,.01,'0.65 0.65 0.65 1')
    if number==1:
        create('experiment_static',*a.obstacle,.8,'0.2 0.2 0.9 1')
        rospy.spin(); return
    create('experiment_person',a.start[0] if number==2 else a.object_x,1.5 if number==2 else a.object_y,.4,.4,1.2,'0.9 0.1 0.1 1')
    state_pub=rospy.Publisher('/gazebo/set_model_state',ModelState,queue_size=1)
    epoch=rospy.Time.now().to_sec()
    def tick(event):
        elapsed=max(0.,rospy.Time.now().to_sec()-epoch)
        state=ModelState(); state.model_name='experiment_person'; state.reference_frame='world'; state.pose.orientation.w=1.; state.pose.position.z=.6
        if number==2:
            state.pose.position.x=min(a.goal[0],a.start[0]+a.object_speed*elapsed); state.pose.position.y=1.5
        else:
            state.pose.position.x=a.object_x; state.pose.position.y=min(2.3,a.object_y+a.object_speed*elapsed)
        state_pub.publish(state)
    timer=rospy.Timer(rospy.Duration(.05),tick)
    rospy.spin()

if __name__=='__main__': main()
