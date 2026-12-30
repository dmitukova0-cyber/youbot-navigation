#!/usr/bin/env python3

import math
import rospy
import numpy as np

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid


class RealLidarMap:

    def __init__(self):
        rospy.init_node("real_lidar_map")

        # Параметры карты
        self.resolution = 0.05
        self.width = 240
        self.height = 240

        self.origin_x = -6.0
        self.origin_y = -6.0

        # Положение центра робота относительно лидара
        self.robot_x = -0.18
        self.robot_y = 0.0

        # Габариты платформы
        self.robot_length = 0.580
        self.robot_width = 0.376

        # Допущение только для неподвижного теста A*
        self.test_mode = rospy.get_param(
            "~test_mode", False
        )
        self.clear_radius = 0.50

        # Публикация карты
        self.map_pub = rospy.Publisher(
            "/map",
            OccupancyGrid,
            queue_size=1,
            latch=True
        )

        # Получение данных лидара
        self.scan_sub = rospy.Subscriber(
            "/scan",
            LaserScan,
            self.scan_callback,
            queue_size=1
        )

        rospy.loginfo("Real LiDAR mapping started")

        if self.test_mode:
            rospy.logwarn(
                "TEST MODE: assumed free space around robot"
            )

    # Перевод координат в индексы клеток
    def world_to_cell(self, x, y):

        i = math.floor(
            (x - self.origin_x) / self.resolution
        )

        j = math.floor(
            (y - self.origin_y) / self.resolution
        )

        return i, j

    # Перевод индексов в координаты центра клетки
    def cell_to_world(self, i, j):

        x = self.origin_x + (i + 0.5) * self.resolution
        y = self.origin_y + (j + 0.5) * self.resolution

        return x, y

    # Проверка границ карты
    def inside(self, x, y):

        return (
            0 <= x < self.width
            and 0 <= y < self.height
        )

    # Алгоритм Брезенхэма
    def raytrace(self, x0, y0, x1, y1):

        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        error = dx + dy

        while True:

            yield x0, y0

            if x0 == x1 and y0 == y1:
                break

            e2 = 2 * error

            if e2 >= dy:
                error += dy
                x0 += sx

            if e2 <= dx:
                error += dx
                y0 += sy

    # Обработка области вокруг робота
    def clear_robot_area(self, data):

        radius = self.clear_radius

        min_i, min_j = self.world_to_cell(
            self.robot_x - radius,
            self.robot_y - radius
        )

        max_i, max_j = self.world_to_cell(
            self.robot_x + radius,
            self.robot_y + radius
        )

        for j in range(min_j, max_j + 1):
            for i in range(min_i, max_i + 1):

                if not self.inside(i, j):
                    continue

                x, y = self.cell_to_world(i, j)

                dx = x - self.robot_x
                dy = y - self.robot_y

                distance = math.hypot(dx, dy)

                # Изменяем только неизвестные клетки
                if distance <= radius and data[j, i] == -1:
                    data[j, i] = 0

    # Обработка данных лидара
    def scan_callback(self, scan):

        # Изначально все клетки неизвестны
        data = np.full(
            (self.height, self.width),
            -1,
            dtype=np.int8
        )

        occupied = set()

        # Начальная клетка — положение лидара
        start_x, start_y = self.world_to_cell(
            0.0, 0.0
        )

        for index, distance in enumerate(scan.ranges):

            # Проверка достоверности отражения
            hit = (
                math.isfinite(distance)
                and scan.range_min <= distance <= scan.range_max
            )

            if not hit:

                # Только для предварительного тестирования
                if not self.test_mode:
                    continue

                distance = scan.range_max

            # Вычисление угла луча
            angle = (
                scan.angle_min
                + index * scan.angle_increment
            )

            # Переход к декартовым координатам
            x = distance * math.cos(angle)
            y = distance * math.sin(angle)

            end_x, end_y = self.world_to_cell(x, y)

            # Клетки вдоль луча
            cells = list(self.raytrace(
                start_x,
                start_y,
                end_x,
                end_y
            ))

            # Свободные клетки
            free_cells = cells[:-1] if hit else cells

            for cx, cy in free_cells:

                if self.inside(cx, cy):
                    data[cy, cx] = 0

            # Занятые клетки
            if hit and self.inside(end_x, end_y):
                occupied.add((end_x, end_y))

        # Препятствия имеют приоритет
        for cx, cy in occupied:
            data[cy, cx] = 100

        # Обработка неизвестной области вокруг робота
        if self.test_mode:
            self.clear_robot_area(data)

        # Формирование сообщения OccupancyGrid
        grid = OccupancyGrid()

        grid.header.stamp = scan.header.stamp
        grid.header.frame_id = scan.header.frame_id

        grid.info.resolution = self.resolution
        grid.info.width = self.width
        grid.info.height = self.height

        grid.info.origin.position.x = self.origin_x
        grid.info.origin.position.y = self.origin_y
        grid.info.origin.orientation.w = 1.0

        grid.data = data.flatten().tolist()

        # Публикация карты
        self.map_pub.publish(grid)


if __name__ == "__main__":
    RealLidarMap()
    rospy.spin()