#!/usr/bin/env python3
"""Verify the display contract against a running isolated Gazebo scene."""
import argparse
import json
from pathlib import Path
import time

import rospy
import tf2_ros
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import OccupancyGrid,Path as RosPath
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import MarkerArray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--objects',type=int,default=2)
    parser.add_argument('--static',type=int,default=1)
    args = parser.parse_args()
    rospy.init_node('verify_scene_display',anonymous=True)
    received = {}
    seen = set()
    subscriptions = []
    contracts = {
        '/map': OccupancyGrid,
        '/experiment/audit_model_states': ModelStates,
        '/youbot/scan_surround': LaserScan,
        '/experiment/detections': PoseArray,
        '/experiment/object_tracks': MarkerArray,
        '/experiment/kalman_tracks': MarkerArray,
        '/experiment/potential_tracks': MarkerArray,
        '/experiment/planned': RosPath,
        '/experiment/actual': RosPath,
    }

    def receive(msg, topic):
        if topic == '/experiment/planned' and not msg.poses:
            return
        if topic.endswith('_tracks') and not msg.markers:
            return
        received[topic] = msg
        if topic == '/experiment/object_tracks':
            seen.update((m.ns,m.id) for m in msg.markers)

    for topic,message_type in contracts.items():
        subscriptions.append(rospy.Subscriber(topic,message_type,receive,callback_args=topic,queue_size=5))
    buffer = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buffer)
    until = time.monotonic()+35
    while time.monotonic() < until:
        if len(received) == len(contracts) and sum(ns=='identity' for ns,_ in seen) >= args.objects:
            break
        time.sleep(.15)
    assert set(received)==set(contracts), sorted(set(contracts)-set(received))
    objects = {i for ns,i in seen if ns=='identity'}
    assert len(objects)>=args.objects,objects
    assert {ns for ns,_ in seen}.issuperset({'identity','measurement','estimate','velocity','start','goal'})
    for topic,kind in contracts.items():
        message = received[topic]
        if kind in (OccupancyGrid,PoseArray,RosPath):
            assert message.header.frame_id == 'youbot/odom'
            assert message.header.stamp > rospy.Time()
        if kind is MarkerArray:
            assert all(m.header.frame_id=='youbot/odom' and m.header.stamp>rospy.Time()
                       for m in message.markers)
    models = [name for name in received['/experiment/audit_model_states'].name]
    assert sum(name.startswith('experiment_static_') for name in models) == args.static
    scan = received['/youbot/scan_surround']
    assert scan.header.frame_id == 'youbot/base_laser_surround_link'
    buffer.lookup_transform('youbot/odom',scan.header.frame_id,scan.header.stamp,rospy.Duration(.2))
    report = dict(passed=True,models=models,marker_ids=sorted(objects),layers=sorted(contracts),
                  scan_frame=scan.header.frame_id,scan_samples=len(scan.ranges),
                  route_points=len(received['/experiment/planned'].poses))
    args.output.write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__ == '__main__':
    main()
