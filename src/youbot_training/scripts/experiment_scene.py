#!/usr/bin/env python3
"""Gazebo fixtures and object motion for experiments."""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import random
import rospy

from geometry_msgs.msg import Pose, PointStamped
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SpawnModel
from nav_msgs.msg import OccupancyGrid

from experiment_common import arguments, make_grid
from crossing_demo import box_sdf


def main():
    index = sys.argv.index('--experiment')
    number = int(sys.argv[index + 1])
    del sys.argv[index:index + 2]

    a = arguments(number)
    rospy.init_node('experiment_scene')

    if a.mode != 'gazebo' or not rospy.get_param('/use_sim_time', False):
        raise RuntimeError('Gazebo only')

    # Режим работы эксперимента
    synthetic = rospy.get_param('~synthetic_measurements', True)
    crossing = rospy.get_param('~crossing', False)

    # Формирование искусственных измерений
    rng = random.Random(a.seed)

    if synthetic:
        measurement = rospy.Publisher(
            a.tracking_topic,
            PointStamped,
            queue_size=10
        )

        def noisy(msg):
            out = PointStamped()
            out.header = msg.header

            out.point.x = msg.point.x + rng.gauss(0, a.noise_std)
            out.point.y = msg.point.y + rng.gauss(0, a.noise_std)

            measurement.publish(out)

        sub = rospy.Subscriber(
            '/experiment/truth',
            PointStamped,
            noisy,
            queue_size=100
        )

    # Подключение к сервису создания моделей Gazebo
    rospy.wait_for_service('/gazebo/spawn_sdf_model', timeout=30)

    spawn = rospy.ServiceProxy(
        '/gazebo/spawn_sdf_model',
        SpawnModel
    )

    def create(name, x, y, sx, sy, sz, color):
        pose = Pose()

        pose.position.x = x
        pose.position.y = y
        pose.position.z = sz / 2
        pose.orientation.w = 1.0

        result = spawn(
            name,
            box_sdf(name, sx, sy, sz, color, True),
            '',
            pose,
            'world'
        )

        if not result.success:
            raise RuntimeError(result.status_message)

    # Формирование карты
    grid, data = make_grid(a)

    pub = rospy.Publisher(
        '/map',
        OccupancyGrid,
        queue_size=1,
        latch=True
    )

    msg = OccupancyGrid()
    msg.header.frame_id = a.frame
    msg.header.stamp = rospy.Time.now()

    msg.info.resolution = grid.res
    msg.info.width = grid.width
    msg.info.height = grid.height
    msg.info.origin.position.x = grid.origin[0]
    msg.info.origin.position.y = grid.origin[1]
    msg.info.origin.orientation.w = 1.0

    msg.data = data

    pub.publish(msg)

    # Создание рабочей области
    xmin, ymin, xmax, ymax = a.bounds

    create(
        'experiment_floor',
        (xmin + xmax) / 2,
        (ymin + ymax) / 2,
        xmax - xmin,
        ymax - ymin,
        0.01,
        '0.65 0.65 0.65 1'
    )

    # Эксперимент 1: статическое препятствие
    if number in (1, 4):
        create(
            'experiment_static',
            *a.obstacle,
            0.8,
            '0.2 0.2 0.9 1'
        )

        if number == 1:
            rospy.spin()
            return

    # Начальные координаты динамического объекта
    if number == 2 and crossing:
        object_x = a.object_x
        object_y = a.object_y

    elif number == 2:
        object_x = a.start[0]
        object_y = 1.5

    else:
        object_x = a.object_x
        object_y = a.object_y

    # Создание динамического объекта
    create(
        'experiment_person',
        object_x,
        object_y,
        0.4,
        0.4,
        1.2,
        '0.9 0.1 0.1 1'
    )

    # Издатель команд изменения положения объекта
    state_pub = rospy.Publisher(
        '/gazebo/set_model_state',
        ModelState,
        queue_size=1
    )

    # Ожидание подключения подписчика Gazebo
    rospy.loginfo('Waiting for Gazebo subscriber...')

    wait_started = time.monotonic()

    while state_pub.get_num_connections() == 0:

        if rospy.is_shutdown():
            return

        if time.monotonic() - wait_started > 30.0:
            raise RuntimeError(
                'Gazebo subscriber connection timeout'
            )

        time.sleep(0.01)

    rospy.loginfo('Gazebo subscriber connected')

    # Время начала движения пока не определено
    epoch = None

    # Обновление положения динамического объекта
    def tick(event):
        nonlocal epoch

        now = rospy.Time.now().to_sec()

        # Начало отсчёта при первом вызове таймера
        if epoch is None:
            epoch = now

            rospy.loginfo(
                'Object motion started at %.3f s',
                epoch
            )

        elapsed = max(0.0, now - epoch)

        state = ModelState()
        state.model_name = 'experiment_person'
        state.reference_frame = 'world'

        state.pose.orientation.w = 1.0
        state.pose.position.z = 0.6

        # Эксперимент 2: поперечное движение
        # Объект движется слева направо
        if number == 2 and crossing:
            state.pose.position.x = a.object_x

            state.pose.position.y = max(
                -2.0,
                a.object_y - a.object_speed * elapsed
            )

        # Эксперимент 2: исходное продольное движение
        elif number == 2:
            state.pose.position.x = min(
                a.goal[0],
                a.start[0] + a.object_speed * elapsed
            )

            state.pose.position.y = 1.5

        # Эксперимент 3: исходный сценарий
        else:
            state.pose.position.x = a.object_x

            state.pose.position.y = min(
                2.3,
                a.object_y + a.object_speed * elapsed
            )

        state_pub.publish(state)

    # Частота обновления положения — 100 Гц
    timer = rospy.Timer(rospy.Duration(0.01), tick)

    rospy.spin()


if __name__ == '__main__':
    main()