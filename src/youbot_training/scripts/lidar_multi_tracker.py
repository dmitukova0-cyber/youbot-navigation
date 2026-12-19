#!/usr/bin/env python3
"""Extract independent moving-object candidates from one timestamped LiDAR scan."""

import math
import time

import yaml

import rospy
import tf2_ros
from geometry_msgs.msg import PointStamped, Pose, PoseArray
from sensor_msgs.msg import LaserScan

from youbot_training.scenes import OBJECT_SIDE, point_clearance, ray_box, read_scene, rectangles
from youbot_training.tracks import fit_box_center


class MultiLidar:
    """Выделяет кластеры после удаления известных статических отражений."""

    def __init__(self):
        rospy.init_node('lidar_multi_tracker')
        self.frame = rospy.get_param('~fixed_frame', 'youbot/odom')
        config = read_scene(rospy.get_param('~scene_file'), rospy.get_param('~scene'))
        boxes = config.get('boxes')
        if boxes is None:
            boxes = [rospy.get_param('~original_box')]
        self.boxes = rectangles(boxes)
        self.bounds = list(map(float, rospy.get_param('~bounds')))
        roi = rospy.get_param('~tracking_roi','')
        if roi:
            xmin,xmax,ymin,ymax = map(float,yaml.safe_load(roi))
            self.bounds = [xmin,ymin,xmax,ymax]

        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer)
        self.retry_tf_after = time.monotonic()+3.
        self.output = rospy.Publisher('/experiment/detections', PoseArray, queue_size=5)
        layout = rospy.get_param('~lidar_layout','surround')
        self.circular = layout == 'surround'
        self.compatibility = rospy.Publisher('/experiment/measurement',PointStamped,queue_size=5)
        self.sub = rospy.Subscriber('/youbot/scan_'+layout,LaserScan,self.scan,queue_size=1)

    def scan(self, message):
        """Приводит лучи к odom на времени скана и публикует даже пустой кадр."""
        stamp = message.header.stamp
        if stamp == rospy.Time() or not (math.isfinite(message.angle_increment)
                                         and message.angle_increment > 0):
            return
        try:
            tf = self.buffer.lookup_transform(self.frame, message.header.frame_id, stamp,
                                              rospy.Duration(.05)).transform
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(4., 'LiDAR scan awaits a timestamped transform: %s', exc)
            now = time.monotonic()
            if now >= self.retry_tf_after and not self.listener.tf_static_sub.get_num_connections():
                # ROS only sends the static transforms when this latched subscription connects.
                self.listener.unregister()
                self.listener = tf2_ros.TransformListener(self.buffer)
                self.retry_tf_after = now+3.
            return
        q = tf.rotation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        origin = tf.translation.x, tf.translation.y
        xmin,ymin,xmax,ymax = self.bounds
        points = []
        clusters = []
        for i,r in enumerate(message.ranges):
            point = None
            if math.isfinite(r) and max(.28,message.range_min) <= r <= message.range_max:
                angle = yaw+message.angle_min+i*message.angle_increment
                direction = math.cos(angle),math.sin(angle)
                x,y = origin[0]+r*direction[0],origin[1]+r*direction[1]
                if (xmin <= x <= xmax and ymin <= y <= ymax and
                        not any(abs(r-ray_box(origin,direction,box)) <= .035 for box in self.boxes)):
                    point = (x,y,i)
            if points and (point is None or math.hypot(point[0]-points[-1][0],point[1]-points[-1][1]) > .14):
                clusters.append(points)
                points = []
            if point is not None:
                points.append(point)
        if points:
            clusters.append(points)
        # В круговом скане два конца массива описывают соседние лучи.
        if (self.circular and len(clusters) > 1 and clusters[0][0][2] == 0
                and clusters[-1][-1][2] == len(message.ranges)-1
                and math.hypot(clusters[0][0][0]-clusters[-1][-1][0],
                               clusters[0][0][1]-clusters[-1][-1][1]) <= .14):
            clusters[0] = clusters.pop()+clusters[0]
        result = PoseArray()
        result.header.frame_id,result.header.stamp = self.frame,stamp
        candidates = []
        for cluster in clusters:
            if len(cluster) < 5:
                continue
            xs,ys,ids = zip(*cluster)
            if not (.075 <= max(max(xs)-min(xs),max(ys)-min(ys)) <= OBJECT_SIDE+.085):
                continue
            first,last = ids[0],ids[-1]
            before = (not self.circular and first==0) or message.ranges[(first-1)%len(message.ranges)] < message.ranges[first]-.07
            after = (not self.circular and last==len(message.ranges)-1) or message.ranges[(last+1)%len(message.ranges)] < message.ranges[last]-.07
            x,y = fit_box_center(list(zip(xs,ys)),origin,OBJECT_SIDE,before,after)
            # Квадратный объект не может иметь центр на измеренной стене.
            if any(point_clearance((x,y),box) < OBJECT_SIDE/2-.03 for box in self.boxes):
                continue
            candidates.append((len(cluster),x,y))
        # Один предмет может дать два фрагмента при частичной окклюзии.
        for _,x,y in sorted(candidates,reverse=True):
            if any(math.hypot(x-p.position.x,y-p.position.y)<.38 for p in result.poses):
                continue
            pose = Pose()
            pose.position.x,pose.position.y = x,y
            pose.orientation.w = 1.
            result.poses.append(pose)
        self.output.publish(result)
        if len(result.poses) == 1:
            point = PointStamped()
            point.header = result.header
            point.point = result.poses[0].position
            self.compatibility.publish(point)


if __name__ == '__main__':
    MultiLidar()
    rospy.spin()
