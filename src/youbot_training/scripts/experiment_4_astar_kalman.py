#!/usr/bin/env python3
"""Experiment 3: Kalman + space-time A* with asynchronous replanning."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time

from concurrent.futures import ThreadPoolExecutor

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import LaserScan
import tf2_ros
from experiment_common import run_main, Tracking
from youbot_training.planning import (
    astar,
    space_time_astar,
    Trajectory,
    segment_safe
)


# =========================================
# РАСЧЁТ НОВОГО МАРШРУТА
# =========================================

def calculate_route(grid, a, start, t0, obstacle, radius):

    started = time.perf_counter()

    speed = a.max_speed * 0.7

    print(
        '[PLAN INPUT]',
        'start=', start,
        'goal=', a.goal,
        'step=', a.step,
        'horizon=', a.horizon,
        'lead=', a.lead,
        'speed=', speed,
        'radius=', radius,
        'prediction_start=', obstacle.start,
        'prediction_end=', obstacle.end,
        'object_now=', obstacle.at(t0),
        'object_after_1s=', obstacle.at(t0+1.0),
        flush=True
    )

    cells = space_time_astar(
        grid,
        grid.cell(*start),
        grid.cell(*a.goal),
        [obstacle],
        t0,
        a.step,
        speed,
        a.horizon,
        radius,
        max_expansions=50000,
        debug=True
    )

    print('[PLAN RAW] states=', len(cells), flush=True)

    route = [
        (
            t0 + k * a.step,
            *grid.world((cx, cy))
        )
        for cx, cy, k in cells
    ]

    if route:

        end = route[-1]

        arrival = end[0] + max(
            a.step,
            math.hypot(
                end[1] - a.goal[0],
                end[2] - a.goal[1]
            ) / speed
        )

        if segment_safe(
            end[1:],
            a.goal,
            end[0],
            arrival,
            [obstacle],
            radius
        ):
            route.append((arrival, *a.goal))
            print('[PLAN END] exact goal accepted', flush=True)

        else:
            print(
                '[PLAN END] exact goal rejected',
                'arrival=', arrival,
                'prediction_end=', obstacle.end,
                flush=True
            )
            route = []

    return route, time.perf_counter() - started


# =========================================
# ПРОВЕРКА ОСТАВШЕЙСЯ ТРАЕКТОРИИ
# =========================================

def route_safe(route, position, now, obstacle, radius):

    if len(route) < 2:
        return False

    scheduled = Trajectory(route)

    if now >= scheduled.end:
        return False

    previous_time = now
    previous_position = position

    for t, x, y in route:

        if t <= now:
            continue

        if not segment_safe(
            previous_position,
            (x, y),
            previous_time,
            t,
            [obstacle],
            radius
        ):
            return False

        previous_time = t
        previous_position = (x, y)

    return True


# =========================================
# ОСНОВНОЙ ЭКСПЕРИМЕНТ
# =========================================

def clearance_valid(rt, now, entry):
    if rt.a.mode != 'gazebo' or entry is None:
        return False
    msg, received = entry
    stamp = msg.header.stamp.to_sec()
    return (stamp > 0 and -0.02 <= now - stamp <= 0.3
            and 0 <= time.monotonic() - received <= 0.3
            and msg.header.frame_id == 'youbot/base_laser_front_link'
            and msg.point.x == 1.0
            and abs(msg.point.y - 0.8) < 1e-6
            and abs(msg.point.z - 0.55) < 1e-6)


def map_segment_free(grid, start, end):
    # Sample the inflated known map, including diagonal corner checks.
    length = math.hypot(end[0]-start[0], end[1]-start[1])
    n = max(1, math.ceil(length / (grid.res * 0.1)))
    previous = grid.cell(*start)
    if not grid.free(previous):
        return False
    for i in range(1, n+1):
        f = i/n
        cell = grid.cell(start[0]+f*(end[0]-start[0]),
                         start[1]+f*(end[1]-start[1]))
        if not grid.free(cell):
            return False
        if cell[0] != previous[0] and cell[1] != previous[1]:
            if not (grid.free((cell[0], previous[1])) and
                    grid.free((previous[0], cell[1]))):
                return False
        previous = cell
    return True


def slow_velocity(rt, s):
    now, x, y, yaw, tw = s
    dx, dy = rt.a.goal[0]-x, rt.a.goal[1]-y
    forward = dx*math.cos(yaw)+dy*math.sin(yaw)
    speed = min(0.08, rt.a.max_speed, max(0., forward))
    vx, vy = speed*math.cos(yaw), speed*math.sin(yaw)
    if not map_segment_free(rt.grid, (x,y), (x+vx*0.5,y+vy*0.5)):
        return 0., 0.
    return vx, vy


def free_velocity(rt, s):
    # Gazebo-only navigation on the known static map.
    now, x, y, yaw, tw = s
    position = (x,y)
    goal = tuple(rt.a.goal)
    if map_segment_free(rt.grid, position, goal):
        target = goal
    else:
        cells = astar(rt.grid, rt.grid.cell(*position), rt.grid.cell(*goal))
        if not cells:
            return 0., 0.
        points = [rt.grid.world(cell) for cell in cells] + [goal]
        target = None
        for point in reversed(points):
            if math.hypot(point[0]-x,point[1]-y) > 0.02 and map_segment_free(rt.grid, position, point):
                target = point
                break
        if target is None:
            return 0., 0.
    dx, dy = target[0]-x, target[1]-y
    distance = math.hypot(dx,dy)
    if distance <= 1e-9:
        return 0., 0.
    speed = min(rt.a.max_speed, distance)
    return speed*dx/distance, speed*dy/distance


def known_map_clear(rt, now, entry, buffer, s, vx, vy):
    # Проверка только для контролируемой симуляции.
    if rt.a.mode != 'gazebo' or entry is None:
        return False

    m, received = entry
    stamp = m.header.stamp.to_sec()

    if not (
        stamp > 0
        and -0.05 <= now - stamp <= 0.3
        and 0 <= time.monotonic() - received <= 0.3
        and m.header.frame_id == 'youbot/base_laser_front_link'
        and len(m.ranges) > 0
        and math.isfinite(m.angle_increment)
        and m.angle_increment > 0
        and math.isfinite(m.angle_min)
        and math.isfinite(m.range_min)
        and math.isfinite(m.range_max)
        and 0 <= m.range_min < m.range_max
    ):
        return False

    try:
        tf = buffer.lookup_transform(
            'youbot/odom',
            m.header.frame_id,
            m.header.stamp,
            rt.rospy.Duration(0.0)
        ).transform
    except (
        tf2_ros.LookupException,
        tf2_ros.ConnectivityException,
        tf2_ros.ExtrapolationException
    ):
        return False

    q = tf.rotation
    yaw = math.atan2(
        2 * (q.w*q.z + q.x*q.y),
        1 - 2 * (q.y*q.y + q.z*q.z)
    )

    ox, oy = tf.translation.x, tf.translation.y
    bx, by, sx, sy = rt.a.obstacle

    xmin, xmax = bx-sx/2, bx+sx/2
    ymin, ymax = by-sy/2, by+sy/2

    _, x, y, _, _ = s

    # Проверяем ближайшие 0.5 секунды движения.
    ex, ey = x + vx*0.5, y + vy*0.5

    if not map_segment_free(rt.grid, (x, y), (ex, ey)):
        return False

    dx, dy = ex-x, ey-y
    length2 = dx*dx + dy*dy
    radius = rt.a.robot_radius + rt.a.max_error

    for i, r in enumerate(m.ranges):
        if r == math.inf:
            continue

        if not math.isfinite(r) or not m.range_min <= r <= m.range_max:
            return False

        angle = yaw + m.angle_min + i*m.angle_increment
        ux, uy = math.cos(angle), math.sin(angle)
        px, py = ox+r*ux, oy+r*uy

        # Расчёт ожидаемого пересечения луча
        # с известным статическим препятствием.
        near, far = 0.0, math.inf

        for origin, direction, lo, hi in (
            (ox, ux, xmin, xmax),
            (oy, uy, ymin, ymax)
        ):
            if abs(direction) < 1e-9:
                if not lo <= origin <= hi:
                    near, far = math.inf, -math.inf
                    break
            else:
                t1 = (lo-origin)/direction
                t2 = (hi-origin)/direction
                near = max(near, min(t1, t2))
                far = min(far, max(t1, t2))

        # Исключаем только отражение, совпадающее
        # с ожидаемой поверхностью известного объекта.
        if near <= far and abs(r-near) <= 0.03:
            continue

        # Проверяем неизвестные отражения
        # относительно предполагаемого перемещения.
        u = 0.0
        if length2 > 1e-12:
            u = max(0.0, min(1.0,
                ((px-x)*dx + (py-y)*dy)/length2))

        distance = math.hypot(
            px-(x+u*dx),
            py-(y+u*dy)
        )

        if distance <= radius:
            return False

    return True


def experiment(rt):

    a = rt.a
    tracking = Tracking(rt)
    clearance = [None]
    scan = [None]
    buffer = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buffer)

    def store_scan(msg):
        scan[0] = (msg, time.monotonic())

    rt.subs.append(rt.rospy.Subscriber(
        '/youbot/scan_front', LaserScan,
        store_scan, queue_size=1))
    def store_clearance(msg):
        clearance[0] = (msg, time.monotonic())
    if a.mode == 'gazebo':
        rt.subs.append(rt.rospy.Subscriber(
            '/experiment/lidar_clearance', PointStamped,
            store_clearance, queue_size=1))
    clear_since = None
    nav_status = None
    discard_task = False
    def set_navigation(status, now):
        nonlocal nav_status
        if nav_status != status:
            rt.rospy.loginfo('Navigation: %s -> %s', nav_status, status)
            nav_status = status
        rt.log.row('navigation', time=now, status=status,
                   tracking_status=tracking.status)

    route = []
    pending_route = []

    next_plan = -math.inf

    planning_task = None

    executor = ThreadPoolExecutor(max_workers=1)

    base_radius = (
        a.robot_radius
        + a.object_radius
        + a.max_error
    )

    try:

        while rt.live():

            s = rt.snapshot()

            if s is None:
                clear_since = None
                continue

            now, x, y, yaw, tw = s

            position = (x, y)

            # Проверка достижения цели
            if math.hypot(
                x - a.goal[0],
                y - a.goal[1]
            ) < 0.08:

                rt.command()
                rt.record(s, (0.0, 0.0), route)
                rt.status = 'goal_reached'
                return

            if not tracking.update(now, allow_prediction=True):
                route = []
                pending_route = []
                next_plan = now
                if planning_task is not None:
                    discard_task = True
                    if planning_task.done() or planning_task.cancel():
                        planning_task = None
                        discard_task = False
                vx, vy = (0.0, 0.0)
                status = 'LOST'
                if tracking.stamp is not None:
                    vx, vy = free_velocity(rt, s)

                    if clear_since is None or now < clear_since:
                        clear_since = now

                    if now - clear_since < 5.0:
                        speed = math.hypot(vx, vy)
                        if speed > 0.08:
                            vx *= 0.08 / speed
                            vy *= 0.08 / speed
                        status = 'CLEARED'
                    else:
                        status = 'FREE_NAVIGATION'

                    if not known_map_clear(
                        rt, now, scan[0], buffer, s, vx, vy
                    ):
                        vx, vy = 0.0, 0.0
                        clear_since = None
                        status = 'BLOCKED'
                else:
                    clear_since = None
                set_navigation(status, now)
                cmd = rt.command(vx, vy, yaw)
                rt.record(s, cmd, route)
                time.sleep(0.05)
                continue

            clear_since = None
            set_navigation(tracking.status, now)

            # При отсутствии свежих измерений
            # увеличиваем защитный радиус
            radius = (
                base_radius
                + tracking.uncertainty_margin(0.15)
            )

            # Во время потери измерений не принимаем
            # новые долгосрочные маршруты.
            if tracking.status == 'PREDICTING':

                pending_route = []

                if planning_task is not None:
                    discard_task = True
                    if planning_task.done() or planning_task.cancel():
                        planning_task = None
                        discard_task = False

            # Прогноз движения объекта
            obstacle = tracking.trajectory(
                now + a.horizon + a.lead + 2.0
            )

            obj = obstacle.at(now)

            distance = math.hypot(
                x - obj[0],
                y - obj[1]
            )

            # Аварийная остановка
            if distance <= radius:

                rt.command()

                route = []
                pending_route = []

                rt.record(
                    s, (0.0, 0.0), route, distance
                )

                time.sleep(0.05)
                continue

            # =====================================
            # ПОЛУЧЕНИЕ РЕЗУЛЬТАТА ПЛАНИРОВАНИЯ
            # =====================================

            if (
                planning_task is not None
                and planning_task.done()
            ):

                candidate, duration = planning_task.result()

                print(
                    '[PLAN RESULT]',
                    'states=', len(candidate),
                    'duration=', duration,
                    'now=', now,
                    'start_time=', candidate[0][0] if candidate else None,
                    'tracking=', tracking.status,
                    'discard=', discard_task,
                    flush=True
                )
                if discard_task:
                    candidate = []
                discard_task = False

                planning_task = None

                # Принимаем только маршрут,
                # время начала которого ещё не прошло
                if (
                    tracking.status == 'TRACKING'
                    and candidate
                    and candidate[0][0] >= now
                ):

                    pending_route = candidate

                else:

                    candidate = []

                rt.plan(
                    candidate,
                    duration,
                    not a.no_prediction
                )

            # =====================================
            # ПЕРЕКЛЮЧЕНИЕ НА НОВЫЙ МАРШРУТ
            # =====================================

            if (
                pending_route
                and now >= pending_route[0][0]
            ):

                candidate = Trajectory(pending_route)

                if now < candidate.end:

                    target = candidate.at(now)

                    error = math.hypot(
                        x - target[0],
                        y - target[1]
                    )

                    if (
                        error <= a.max_error
                        and route_safe(
                            pending_route,
                            position,
                            now,
                            obstacle,
                            radius
                        )
                    ):

                        route = pending_route
                        print('[PLAN ACTIVATE] ACCEPTED', flush=True)

                    elif not route:

                        next_plan = now

                pending_route = []

            # =====================================
            # ЗАПУСК ФОНОВОГО ПЛАНИРОВАНИЯ
            # =====================================

            if (
                tracking.status == 'TRACKING'
                and planning_task is None
                and not pending_route
                and now >= next_plan
            ):

                t0 = now + a.lead

                # Если робот движется, новый маршрут
                # начинается из прогнозируемой точки
                # действующей траектории
                start = position

                if len(route) > 1:

                    scheduled = Trajectory(route)

                    if scheduled.start <= t0 <= scheduled.end:

                        start = scheduled.at(t0)

                    elif t0 > scheduled.end:

                        start = route[-1][1:]

                discard_task = False
                planning_task = executor.submit(
                    calculate_route,
                    rt.grid,
                    a,
                    start,
                    t0,
                    obstacle,
                    radius
                )

                next_plan = now + a.replan_period

            # =====================================
            # СЛЕДОВАНИЕ ПО ДЕЙСТВУЮЩЕМУ МАРШРУТУ
            # =====================================

            vx = 0.0
            vy = 0.0

            if len(route) > 1:

                scheduled = Trajectory(route)

                if now >= scheduled.end:

                    route = []
                    next_plan = now

                elif now >= scheduled.start:

                    target = scheduled.at(now)

                    future = min(
                        now + 0.15,
                        scheduled.end
                    )

                    look = scheduled.at(future)

                    tracking_error = math.hypot(
                        x - target[0],
                        y - target[1]
                    )

                    dt = future - now

                    if (
                        tracking_error > a.max_error
                        or dt <= 0
                        or not segment_safe(
                            position,
                            look,
                            now,
                            future,
                            [obstacle],
                            radius
                        )
                    ):

                        route = []
                        pending_route = []
                        next_plan = now

                    else:

                        vx_plan = (
                            look[0] - target[0]
                        ) / dt

                        vy_plan = (
                            look[1] - target[1]
                        ) / dt

                        vx_correction = 1.5 * (
                            target[0] - x
                        )

                        vy_correction = 1.5 * (
                            target[1] - y
                        )

                        vx = vx_plan + vx_correction
                        vy = vy_plan + vy_correction
            # Ограничение движения при отсутствии измерений
            if tracking.status == 'PREDICTING':

                remaining = min(
                    tracking.max_prediction_time - tracking.age,
                    tracking.max_prediction_time
                    - (time.monotonic() - tracking.received)
                )

                if (
                    remaining <= 0.15
                    or tracking.filter.position_uncertainty(
                        tracking.age + 0.15
                    ) > tracking.max_uncertainty
                ):

                    vx = 0.0
                    vy = 0.0

                    route = []
                    pending_route = []

                    next_plan = now

            # =====================================
            # ПРОВЕРКА ФАКТИЧЕСКОЙ КОМАНДЫ
            # =====================================

            speed = math.hypot(vx, vy)

            if speed > a.max_speed:

                scale = a.max_speed / speed

                vx *= scale
                vy *= scale

            check_time = 0.15

            predicted_position = (
                x + vx * check_time,
                y + vy * check_time
            )

            if (
                not map_segment_free(
                    rt.grid, position, predicted_position
                )
                or not segment_safe(
                    position,
                    predicted_position,
                    now,
                    now + check_time,
                    [obstacle],
                    radius
                )
            ):

                vx = 0.0
                vy = 0.0

                route = []
                pending_route = []
                next_plan = now

            # Отправка команды через watchdog
            cmd = rt.command(vx, vy, yaw)

            # Запись результатов
            rt.record(
                s,
                cmd,
                route,
                distance
            )

            time.sleep(0.05)

        rt.status = 'timeout_or_interrupted'

    finally:

        rt.command()

        if planning_task is not None:
            planning_task.cancel()

        executor.shutdown(wait=True)


if __name__ == '__main__':
    run_main(experiment, 4)
