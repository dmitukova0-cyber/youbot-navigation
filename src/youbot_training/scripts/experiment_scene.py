#!/usr/bin/env python3
"""Gazebo fixtures and object motion for experiments."""

import math
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rospy
from std_msgs.msg import Bool

from geometry_msgs.msg import Pose
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SpawnModel
from nav_msgs.msg import OccupancyGrid

from experiment_common import arguments, make_grid, static_box, static_boxes
from crossing_demo import box_sdf
from gazebo_object_tracker import GazeboObjectTracker
from youbot_training.scenes import COLORS, OBJECT_SIDE, scene_motions


def scenario_position(a, elapsed):
    """Задаёт воспроизводимую траекторию сцены независимо от предиктора."""
    scenario = a.motion_scenario
    speed = a.object_speed
    x, y = a.object_x, a.object_y
    if scenario == 'stationary':
        return x, y
    direction = -1. if y >= 0. else 1.
    end_y = direction*2.
    if scenario == 'uniform':
        return x, y+direction*min(abs(end_y-y), speed*elapsed)
    if scenario == 'variable_speed':
        speeds = (0.12, 0.22, 0.05, 0.0,
                  0.18, 0.08, 0.15, 0.0)

        interval = 4.0
        travel = 0.0

        for i, velocity in enumerate(speeds):
            dt = min(interval, max(0.0, elapsed - i * interval))
            travel += velocity * dt

        return x, y + direction * min(abs(end_y - y), travel)

    if scenario == 'speed_change':
        # Первые пять секунд движение вдвое медленнее номинального.
        travel = speed*(.5*min(5., elapsed)+1.5*max(0., elapsed-5.))
        return x, y+direction*min(abs(end_y-y), travel)
    if scenario == 'turn':
        # Четверть окружности с заданной касательной, затем движение вдоль X.
        radius = .6
        angle = min(math.pi/2, speed*elapsed/radius)
        tail = max(0., speed*elapsed-radius*math.pi/2)
        return min(x+1.4, x+radius*(1.-math.cos(angle))+tail), y+direction*radius*math.sin(angle)
    bx, by, sx, _ = a.obstacle
    if scenario == 'near_wall':
        # Изгиб вдоль левой стороны стены без пересечения с ней.
        travel = min(3.2, speed*elapsed)
        return bx-sx/2-.45-.2*math.cos(math.pi*travel/3.2), by-1.6+travel
    if scenario == 'occlusion':
        # Поперечный проход позади преграды от штатной точки старта робота.
        return bx+sx/2+.5, by-1.6+min(3.2, speed*elapsed)
    raise ValueError('scenario_position requires an optional motion scenario')


def motion_gate():
    started = [False]

    def callback(msg):
        if msg.data:
            started[0] = True

    subscriber = rospy.Subscriber(
        '/experiment/start_motion',
        Bool,
        callback,
        queue_size=1
    )
    return started, subscriber


def run_configured_scene(a, create):
    """Создаёт независимые движущиеся модели и отдельно публикует измеренную истину Gazebo."""
    for i, box in enumerate(static_boxes(a)):
        create(f'experiment_static_{i}',*box,.8,'0.20 0.28 0.82 1')
    started, motion_sub = motion_gate()

    rospy.loginfo('Waiting for initial robot path...')

    while not started[0] and not rospy.is_shutdown():
        time.sleep(0.02)

    if rospy.is_shutdown():
        return

    motions = scene_motions(a.scene_config,a.seed)
    for i,motion in enumerate(motions):
        create(motion.name,*motion.position(0.),OBJECT_SIDE,OBJECT_SIDE,1.2,
               ' '.join(map(str,(*COLORS[i%len(COLORS)],1.))))
    state_pub = rospy.Publisher('/gazebo/set_model_state',ModelState,queue_size=20)
    epoch = None

    def tick(_event):
        nonlocal epoch
        if not started[0]:
            return
        if not state_pub.get_num_connections():
            return
        now = rospy.Time.now().to_sec()
        if epoch is None or now < epoch:
            epoch = now
        for motion in motions:
            state = ModelState()
            state.model_name,state.reference_frame = motion.name,'world'
            state.pose.orientation.w = 1.
            state.pose.position.z = .6
            state.pose.position.x,state.pose.position.y = motion.position(now-epoch)
            state_pub.publish(state)

    timer = rospy.Timer(rospy.Duration(.02),tick,reset=True)
    rospy.spin()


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

        description = box_sdf(name, sx, sy, sz, color, True)
        if number == 4 and name != 'experiment_floor':
            description = description.replace('</link>', (
                '<sensor name="contact" type="contact"><always_on>true</always_on>'
                '<update_rate>25</update_rate><contact><collision>collision</collision></contact>'
                '<plugin name="report_contact" filename="libgazebo_ros_bumper.so">'
                '<bumperTopicName>/experiment/contacts</bumperTopicName>'
                '<frameName>world</frameName></plugin></sensor></link>'))
        result = spawn(
            name,
            description,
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

    # Карта и движущиеся модели используют одну эпоху Gazebo.
    clock_deadline = time.monotonic()+3.
    while rospy.Time.now() == rospy.Time() and not rospy.is_shutdown():
        if time.monotonic() >= clock_deadline:
            raise RuntimeError('Gazebo did not publish /clock')
        time.sleep(.01)
    msg.header.stamp = rospy.Time.now()
    pub.publish(msg)

    if a.scene != 'original':
        run_configured_scene(a,create)
        return

    # Эксперимент 1: статическое препятствие
    if static_box(a) is not None:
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
    if a.motion_scenario != 'original':
        object_x, object_y = scenario_position(a, 0.)
    elif number == 2 and crossing:
        object_x = a.object_x
        object_y = a.object_y

    elif number == 2:
        object_x = a.start[0]
        object_y = 1.5

    else:
        object_x = a.object_x
        object_y = a.object_y

    started, motion_sub = (
        motion_gate() if number == 4 else ([True], None)
    )

    while not started[0] and not rospy.is_shutdown():
        time.sleep(0.02)

    if rospy.is_shutdown():
        return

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

    if synthetic:
        # Виртуальный датчик читает состояние Gazebo самостоятельно.
        GazeboObjectTracker(model_name='experiment_person', fixed_frame=a.frame,
                                     output=a.tracking_topic, noise_std=a.noise_std, seed=a.seed)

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

        if not started[0]:
            return

        now = rospy.Time.now().to_sec()

        # Начало отсчёта при первом вызове таймера
        if epoch is None or now < epoch:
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
        if a.motion_scenario != 'original':
            state.pose.position.x, state.pose.position.y = scenario_position(a, elapsed)
        elif number == 2 and crossing:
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
    timer = rospy.Timer(rospy.Duration(0.01), tick, reset=True)

    rospy.spin()


if __name__ == '__main__':
    main()