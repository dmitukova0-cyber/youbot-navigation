#!/usr/bin/env python3
"""Single-object lidar tracker with measurement quality checks."""

import math
import rospy
import tf2_ros
import tf2_geometry_msgs

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import LaserScan


class LidarTracker:

    def __init__(self):
        rospy.init_node('lidar_object_tracker')

        self.frame = rospy.get_param(
            '~fixed_frame', 'youbot/odom'
        )

        self.roi = rospy.get_param(
            '~roi', [1.5, 2.5, -2.1, 2.1]
        )

        self.size = float(
            rospy.get_param('~object_size', 0.4)
        )

        self.min_points = int(
            rospy.get_param('~min_points', 5)
        )

        self.edge_margin = math.radians(
            rospy.get_param('~edge_margin_deg', 2.0)
        )

        self.cluster_gap = float(
            rospy.get_param('~cluster_gap', 0.15)
        )

        self.buffer = tf2_ros.Buffer()

        self.listener = tf2_ros.TransformListener(
            self.buffer
        )

        self.pub = rospy.Publisher(
            '/tracked_object/position',
            PointStamped,
            queue_size=10
        )

        rospy.Subscriber(
            '/youbot/scan_front',
            LaserScan,
            self.callback,
            queue_size=1
        )

    def callback(self, m):

        if m.header.stamp == rospy.Time():
            return

        try:
            transform = self.buffer.lookup_transform(
                self.frame,
                m.header.frame_id,
                m.header.stamp,
                rospy.Duration(0.1)
            )

        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException
        ):
            return

        clusters = []
        cluster = []
        prev = None

        # Формирование кластеров

        for i, r in enumerate(m.ranges):

            if (
                not math.isfinite(r)
                or not m.range_min <= r <= m.range_max
            ):
                if cluster:
                    clusters.append(cluster)

                cluster = []
                prev = None
                continue

            angle = m.angle_min + i * m.angle_increment

            point = PointStamped()
            point.header = m.header

            point.point.x = r * math.cos(angle)
            point.point.y = r * math.sin(angle)

            p = tf2_geometry_msgs.do_transform_point(
                point, transform
            ).point

            # Проверка рабочей области

            if not (
                self.roi[0] <= p.x <= self.roi[1]
                and self.roi[2] <= p.y <= self.roi[3]
            ):
                if cluster:
                    clusters.append(cluster)

                cluster = []
                prev = None
                continue

            # Проверка расстояния между точками

            if prev is not None:

                distance = math.hypot(
                    p.x - prev[0],
                    p.y - prev[1]
                )

                if distance > self.cluster_gap:
                    clusters.append(cluster)
                    cluster = []

            # Сохраняем координаты и угол луча

            cluster.append((p.x, p.y, angle))
            prev = (p.x, p.y)

        if cluster:
            clusters.append(cluster)

        # Проверка количества точек

        clusters = [
            c for c in clusters
            if len(c) >= self.min_points
        ]

        if not clusters:
            rospy.logwarn_throttle(
                2.0,
                'Lidar: no valid object cluster'
            )
            return

        # Выбор крупнейшего кластера

        c = max(clusters, key=len)

        xs, ys, angles = zip(*c)

        # Проверка размеров кластера

        if (
            max(xs) - min(xs) > self.size + 0.1
            or max(ys) - min(ys) > self.size + 0.1
        ):
            rospy.logwarn_throttle(
                2.0,
                'Lidar: invalid cluster dimensions'
            )
            return

        # Проверка близости к границе поля зрения

        lower_limit = m.angle_min + self.edge_margin
        upper_limit = m.angle_max - self.edge_margin

        if (
            min(angles) <= lower_limit
            or max(angles) >= upper_limit
        ):
            rospy.logwarn_throttle(
                2.0,
                'Lidar: object near field-of-view boundary'
            )
            return

        # Определение центра объекта

        sensor = transform.transform.translation

        def center(values, origin):

            lo = min(values)
            hi = max(values)

            mid = (lo + hi) / 2

            correction = max(
                0.0, self.size - (hi - lo)
            ) / 2

            return mid + math.copysign(
                correction, mid - origin
            )

        # Публикация достоверного измерения

        out = PointStamped()

        out.header.stamp = m.header.stamp
        out.header.frame_id = self.frame

        out.point.x = center(xs, sensor.x)
        out.point.y = center(ys, sensor.y)

        self.pub.publish(out)


if __name__ == '__main__':
    LidarTracker()
    rospy.spin()