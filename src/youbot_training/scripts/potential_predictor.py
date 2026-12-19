#!/usr/bin/env python3
"""ROS-адаптер прогноза объекта с отталкиванием от статической карты."""
from collections import deque
import csv
import json
from pathlib import Path
from tempfile import mkdtemp
import math
import threading
import time

import rospy
import tf
import tf2_geometry_msgs  # Регистрация PointStamped в TF2.
import tf2_ros
from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Path as RosPath
from visualization_msgs.msg import MarkerArray
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_common import force_rows
from experiment_display import force_markers
from youbot_training.prediction import (
    KalmanCV, POTENTIAL_DEFAULTS, PotentialForcePredictor, StaticObstacles,
    preferred_velocity,
)


class PotentialPredictor:
    """Оценивает состояние на времени измерения и публикует единый прогноз."""

    def __init__(self):
        rospy.init_node('potential_predictor')
        self.frame = rospy.get_param('~fixed_frame', 'youbot/odom').lstrip('/')
        self.horizon = float(rospy.get_param('~prediction_horizon', 3.))
        self.q = float(rospy.get_param('~process_noise', .1))
        self.r = float(rospy.get_param('~measurement_noise', .0025))
        self.max_gap = float(rospy.get_param('~max_measurement_gap', 1.))
        self.max_age = float(rospy.get_param('~max_measurement_age', .5))
        self.preference = rospy.get_param('~preferred_velocity', 'mean')
        self.force_file = None
        if rospy.get_param('~diagnostics', False):
            self.force_scale = float(rospy.get_param('~force_scale', .6))
            if not math.isfinite(self.force_scale) or self.force_scale <= 0.:
                raise ValueError('force scale must be finite and positive')
            root = Path(rospy.get_param('~diagnostic_output')).expanduser()
            root.mkdir(parents=True,exist_ok=True)
            self.force_file = Path(mkdtemp(prefix='potential_',dir=root))/'potential_forces.csv'
            self.force_pub = rospy.Publisher('/experiment/potential_forces',MarkerArray,queue_size=1)
            rospy.loginfo('Potential diagnostics: %s',self.force_file.parent)
        if (not self.frame or self.preference not in ('current', 'mean')
                or not all(math.isfinite(v) and v > 0.
                           for v in (self.horizon, self.max_gap, self.max_age))):
            raise ValueError('invalid potential predictor configuration')
        self.model = PotentialForcePredictor(**{
            key: rospy.get_param('~'+key, value) for key, value in POTENTIAL_DEFAULTS.items()
        })
        self.filter = KalmanCV(self.q, self.r)
        self.history = deque(maxlen=5)
        self.stamp = self.clock = self.obstacles = self.received = None
        self.active = False
        self.lock = threading.RLock()
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, queue_size=10)
        prefix = '/prediction/potential/'
        self.position_pub = rospy.Publisher(prefix+'position', PointStamped, queue_size=10)
        self.velocity_pub = rospy.Publisher(prefix+'velocity', TwistStamped, queue_size=10)
        self.path_pub = rospy.Publisher(prefix+'path', RosPath, queue_size=10)
        self.map_sub = rospy.Subscriber(rospy.get_param('~map_topic', '/map'),
                                        OccupancyGrid, self.update_map, queue_size=1)
        self.measurement_sub = rospy.Subscriber(
            rospy.get_param('~input_topic', '/tracked_object/position'),
            PointStamped, self.update, queue_size=10)
        self.timer = rospy.Timer(rospy.Duration(.1), self.expire, reset=True)

    def update_map(self, msg):
        """Переводит занятые клетки исходной карты в физические границы."""
        try:
            if msg.header.frame_id.lstrip('/') != self.frame:
                raise ValueError('map frame differs from fixed_frame')
            q = msg.info.origin.orientation
            quaternion = (q.x, q.y, q.z, q.w)
            if not math.isclose(math.hypot(math.hypot(q.x, q.y), math.hypot(q.z, q.w)),
                                1., abs_tol=.01):
                raise ValueError('invalid map orientation')
            roll, pitch, yaw = tf.transformations.euler_from_quaternion(quaternion)
            if abs(roll)+abs(pitch) > 1e-6:
                raise ValueError('map is not planar')
            p = msg.info.origin.position
            obstacles = StaticObstacles.from_grid(msg.info.width, msg.info.height,
                                                  msg.info.resolution, msg.data, (p.x, p.y), yaw)
        except ValueError as exc:
            obstacles = None
            rospy.logwarn_throttle(2., 'Potential predictor: %s', exc)
        with self.lock:
            self.obstacles = obstacles
            self.invalidate()
            if self.force_file is not None and obstacles is not None:
                c,s = obstacles.cos,obstacles.sin
                ox,oy = obstacles.origin
                polygons = [[[ox+c*x-s*y,oy+s*x+c*y] for x,y in
                             ((a,b),(d,b),(d,e),(a,e))]
                            for group in obstacles.components for a,b,d,e in group]
                self.force_file.with_name('metadata.json').write_text(
                    json.dumps(dict(map_polygons=polygons)),encoding='utf-8')

    def invalidate(self):
        """Отзывает путь при потере данных с исходной меткой измерения."""
        if self.active:
            path = RosPath()
            path.header.frame_id = self.frame
            path.header.stamp = self.stamp
            self.path_pub.publish(path)
            self.active = False

    def reset_estimate(self):
        """Сбрасывает состояние, принадлежащее предыдущей серии измерений."""
        self.invalidate()
        self.filter = KalmanCV(self.q, self.r)
        self.history.clear()
        self.stamp = self.received = None

    def update_clock(self, now):
        """Обнаруживает смену эпохи времени Gazebo."""
        if self.clock is not None and now < self.clock:
            self.reset_estimate()
        self.clock = now

    def expire(self, _event):
        """Проверяет свежесть измерения даже при отсутствии новых сообщений."""
        with self.lock:
            now = rospy.Time.now()
            self.update_clock(now)
            if self.stamp is not None and (
                    (now-self.stamp).to_sec() > self.max_age
                    or time.monotonic()-self.received > self.max_age):
                self.invalidate()

    def update(self, msg):
        """Принимает только свежие и упорядоченные измерения в fixed_frame."""
        received = time.monotonic()
        stamp = msg.header.stamp
        if not msg.header.frame_id or stamp == rospy.Time():
            return
        try:
            if msg.header.frame_id.lstrip('/') != self.frame:
                msg = self.buffer.transform(msg, self.frame, rospy.Duration(.05))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(2., 'Potential predictor TF: %s', exc)
            return
        if not all(math.isfinite(v) for v in (msg.point.x, msg.point.y, msg.point.z)):
            return
        with self.lock:
            now = rospy.Time.now()
            self.update_clock(now)
            if not 0. <= (now-stamp).to_sec() <= self.max_age:
                return
            dt = None if self.stamp is None else (stamp-self.stamp).to_sec()
            if dt is not None and dt <= 1e-4:
                return
            if dt is not None and (dt > self.max_gap or received-self.received > self.max_gap):
                self.reset_estimate()
                dt = None
            state = self.filter.update((msg.point.x, msg.point.y), dt)
            self.stamp, self.received = stamp, received
            if dt is not None:
                self.history.append(state[2:])
            desired = preferred_velocity(state[2:], self.history, self.preference)
            if self.obstacles is None:
                rospy.logwarn_throttle(5., 'Potential predictor: no usable map; static interaction disabled')
            forces = [] if self.force_file is not None else None
            try:
                # Отсчёт в модели относительный. ROS Time сохраняет исходные наносекунды.
                samples = self.model.predict(state,0.,self.horizon,self.obstacles,desired,
                                             diagnostics=None if forces is None else forces.append)
            except ValueError as exc:
                self.invalidate()
                rospy.logwarn_throttle(2., 'Potential prediction rejected: %s', exc)
                return
            if time.monotonic()-received > self.max_age:
                self.invalidate()
                return
            self.publish(state, samples)
            if forces:
                self.publish_diagnostics(stamp.to_sec(),forces)

    def publish_diagnostics(self,stamp,forces):
        for sample in forces:
            sample['target_time'] += stamp
        rows = iter(force_rows(stamp,1,forces))
        first = next(rows)
        new_file = not self.force_file.exists()
        with self.force_file.open('a',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=first)
            if new_file:
                writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        self.force_pub.publish(force_markers(rospy,self.frame,stamp,{1:forces[0]},self.force_scale))

    def publish(self, state, samples):
        """Присваивает оценке и пути метку принятого измерения."""
        pos = PointStamped()
        pos.header.stamp, pos.header.frame_id = self.stamp, self.frame
        pos.point.x, pos.point.y = state[:2]
        vel = TwistStamped()
        vel.header = pos.header
        vel.twist.linear.x, vel.twist.linear.y = state[2:]
        path = RosPath()
        path.header = pos.header
        for offset, x, y in samples:
            pose = PoseStamped()
            pose.header.stamp = self.stamp + rospy.Duration.from_sec(offset)
            pose.header.frame_id = self.frame
            pose.pose.position.x, pose.pose.position.y = x, y
            pose.pose.orientation.w = 1.
            if path.poses and pose.header.stamp <= path.poses[-1].header.stamp:
                rospy.logwarn_throttle(2., 'Potential prediction step below ROS time precision')
                self.invalidate()
                return
            path.poses.append(pose)
        self.position_pub.publish(pos)
        self.velocity_pub.publish(vel)
        self.path_pub.publish(path)
        self.active = True


if __name__ == '__main__':
    PotentialPredictor()
    rospy.spin()
