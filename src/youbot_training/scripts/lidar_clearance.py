#!/usr/bin/env python3
"""Forward lidar corridor monitoring."""

import math
import rospy

from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PointStamped


class LidarClearance:

    def __init__(self):

        rospy.init_node('lidar_clearance')

        # Параметры проверяемой области

        self.length = float(
            rospy.get_param('~length', 0.8)
        )

        self.half_width = float(
            rospy.get_param('~half_width', 0.55)
        )

        self.margin = float(
            rospy.get_param('~margin', 0.05)
        )

        self.required_scans = int(
            rospy.get_param('~required_scans', 5)
        )

        self.timeout = float(
            rospy.get_param('~timeout', 0.3)
        )

        self.future_tolerance = float(
            rospy.get_param('~future_tolerance', 0.02)
        )

        self.clear_count = 0
        self.direction_counts = [0, 0, 0]
        self.direction_pub = rospy.Publisher(
            '/experiment/lidar_direction_clearance', PointStamped, queue_size=1)
        self.last_stamp = None

        # Публикация результата проверки
        #
        # point.x = 1: коридор свободен
        # point.x = 0: коридор не подтверждён
        # point.y = длина коридора
        # point.z = половина ширины

        self.pub = rospy.Publisher(
            '/experiment/lidar_clearance',
            PointStamped,
            queue_size=1
        )

        self.sub = rospy.Subscriber(
            '/youbot/scan_front',
            LaserScan,
            self.callback,
            queue_size=1
        )

    # =====================================
    # ПЕРЕСЕЧЕНИЕ ЛУЧА С КОРИДОРОМ
    # =====================================

    def required_range(self, angle, direction=0):

        dx = math.cos(angle)
        dy = math.sin(angle)

        if dx <= 0.0:
            return None

        # Пересечение с передней границей

        front = self.length / dx

        # Пересечение с боковой границей

        if abs(dy) > 1e-9:

            side = (
                (self.half_width + (0.25 * self.length if direction * dy > 0 else 0.0)) / abs(dy)
            )

        else:

            side = math.inf

        return min(front, side)

    # =====================================
    # ПРОВЕРКА ЛАЗЕРНОГО СКАНА
    # =====================================

    def corridor_clear(self, m, direction=0):

        if not m.ranges:
            return False

        if (
            not math.isfinite(m.angle_min)
            or not math.isfinite(m.angle_increment)
            or m.angle_increment <= 0
            or not math.isfinite(m.range_min)
            or not math.isfinite(m.range_max)
            or m.range_min < 0
            or m.range_max <= m.range_min
        ):
            return False

        last_angle = (
            m.angle_min
            + (len(m.ranges) - 1)
            * m.angle_increment
        )

        # Проверяем наличие почти полного
        # переднего поля зрения.

        if (
            m.angle_min > -math.radians(89)
            or last_angle < math.radians(89)
        ):
            return False

        checked = 0

        for i, r in enumerate(m.ranges):

            angle = (
                m.angle_min
                + i * m.angle_increment
            )

            required = self.required_range(
                angle, direction
            )

            if required is None:
                continue

            required += self.margin

            checked += 1

            # Недостоверные значения

            if math.isnan(r) or r == -math.inf:
                return False

            # Коридор выходит за дальность лидара

            if required > m.range_max:
                return False

            # Для текущей модели Gazebo:
            # положительная бесконечность означает
            # отсутствие отражения до range_max.

            if r == math.inf:
                continue

            # Проверка допустимого диапазона

            if not m.range_min <= r <= m.range_max:
                return False

            # Луч встретил препятствие
            # внутри проверяемого коридора.

            if r <= required:
                return False

        return checked > 0

    # =====================================
    # ПУБЛИКАЦИЯ РЕЗУЛЬТАТА
    # =====================================

    def publish(self, m, clear):

        out = PointStamped()

        out.header = m.header

        out.point.x = 1.0 if clear else 0.0
        out.point.y = self.length
        out.point.z = self.half_width

        self.pub.publish(out)
        directional = PointStamped()
        directional.header = m.header
        directional.point.x = float(sum(
            (1 << i) for i, count in enumerate(self.direction_counts)
            if count >= self.required_scans))
        directional.point.y = self.length
        directional.point.z = self.half_width
        self.direction_pub.publish(directional)

    # =====================================
    # ОБРАБОТКА СКАНА
    # =====================================

    
    def callback(self, m):

        stamp = m.header.stamp.to_sec()
        now = rospy.Time.now().to_sec()

        age = now - stamp

        if (
            stamp <= 0
            or age < -self.future_tolerance
            or age > self.timeout
        ):

            rospy.logwarn(
                'CLEARANCE RESET: invalid scan time | '
                'stamp=%.6f now=%.6f age=%.6f',
                stamp,
                now,
                age
            )

            self.clear_count = 0
            self.direction_counts = [0, 0, 0]
            self.publish(m, False)
            return

        if self.last_stamp is not None:

            dt = stamp - self.last_stamp

            if dt <= 0:

                rospy.logwarn(
                    'CLEARANCE RESET: non-positive dt | '
                    'dt=%.6f',
                    dt
                )

                self.clear_count = 0
                self.direction_counts = [0, 0, 0]
                self.publish(m, False)
                return

            if dt > self.timeout:

                rospy.logwarn(
                    'CLEARANCE RESET: scan gap | '
                    'dt=%.6f',
                    dt
                )

                self.clear_count = 0
                self.direction_counts = [0, 0, 0]

        self.last_stamp = stamp

        if self.corridor_clear(m):

            self.clear_count = min(
                self.clear_count + 1,
                self.required_scans
            )

        else:

            rospy.logwarn(
                'CLEARANCE RESET: corridor check failed'
            )

            self.clear_count = 0

        clear = (
            self.clear_count
            >= self.required_scans
        )

        for i, direction in enumerate((0, 1, -1)):
            if self.corridor_clear(m, direction):
                self.direction_counts[i] = min(self.required_scans, self.direction_counts[i] + 1)
            else:
                self.direction_counts[i] = 0
        self.publish(m, clear)

        if clear:

            rospy.loginfo_throttle(
                2.0,
                'Lidar clearance: CLEAR'
            )

        else:

            rospy.loginfo_throttle(
                2.0,
                'Lidar clearance: NOT CONFIRMED'
            )



if __name__ == '__main__':

    LidarClearance()

    rospy.spin()
