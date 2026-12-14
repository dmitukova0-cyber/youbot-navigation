
#!/usr/bin/env python3
"""Experiment 3: Kalman predictions constrain space-time A* and timed execution."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time

from experiment_common import run_main, Tracking
from youbot_training.planning import (
    space_time_astar,
    Trajectory,
    segment_safe
)


def experiment(rt):
    a = rt.a
    tracking = Tracking(rt)

    route = []
    next_plan = -math.inf

    radius = (
        a.robot_radius
        + a.object_radius
        + a.max_error
    )

    while rt.live():

        s = rt.snapshot()

        if s is None:
            continue

        now, x, y, yaw, tw = s

        # Обновление фильтра Калмана
        if not tracking.update(now):
            rt.command()
            time.sleep(0.05)
            continue

        # Прогноз движения препятствия
        obstacle = tracking.trajectory(
            now + a.horizon + a.lead + 2.0
        )

        obj = obstacle.at(now)

        distance = math.hypot(
            x - obj[0],
            y - obj[1]
        )

        # Проверка достижения цели
        if math.hypot(
            x - a.goal[0],
            y - a.goal[1]
        ) < 0.08:

            rt.command()
            rt.record(s, (0.0, 0.0), route, distance)
            rt.status = 'goal_reached'
            return

        # Аварийная остановка при опасном сближении
        if distance <= radius:

            rt.command()
            route = []

            rt.record(
                s, (0.0, 0.0), route, distance
            )

            time.sleep(0.05)
            continue

        # =========================================
        # ПЛАНИРОВАНИЕ A* + КАЛМАН
        # =========================================

        if now >= next_plan or not route:

            rt.command()

            started = time.perf_counter()
            t0 = now + a.lead

            cells = space_time_astar(
                rt.grid,
                rt.grid.cell(x, y),
                rt.grid.cell(*a.goal),
                [obstacle],
                t0,
                a.step,
                a.max_speed * 0.7,
                a.horizon,
                radius,
                max_expansions=50000
            )

            route = [
                (
                    t0 + k * a.step,
                    *rt.grid.world((cx, cy))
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
                    ) / (a.max_speed * 0.7)
                )

                if segment_safe(
                    end[1:],
                    a.goal,
                    end[0],
                    arrival,
                    [obstacle],
                    radius
                ):

                    route.append(
                        (arrival, *a.goal)
                    )

                else:
                    route = []

            # Проверяем безопасность ожидания
            if not segment_safe(
                (x, y),
                (x, y),
                now,
                t0,
                [obstacle],
                radius
            ):
                route = []

            rt.plan(
                route,
                time.perf_counter() - started,
                not a.no_prediction
            )

            next_plan = (
                now
                + a.replan_period
                + a.lead
            )

            rt.record(
                s,
                (0.0, 0.0),
                route,
                distance
            )

            if not route:
                time.sleep(0.15)

            continue

        # =========================================
        # СЛЕДОВАНИЕ ПО ВРЕМЕННОЙ ТРАЕКТОРИИ
        # =========================================

        vx = 0.0
        vy = 0.0

        if len(route) > 1:

            scheduled = Trajectory(route)

            # Время маршрута закончилось
            if now >= scheduled.end:

                rt.command()
                route = []

                rt.record(
                    s,
                    (0.0, 0.0),
                    route,
                    distance
                )

                continue

            # Маршрут уже должен выполняться
            elif now >= scheduled.start:

                target = scheduled.at(now)

                future = min(
                    now + 0.15,
                    scheduled.end
                )

                look = scheduled.at(future)

                # Проверяем ошибку следования
                tracking_error = math.hypot(
                    x - target[0],
                    y - target[1]
                )

                # Проверяем безопасность перехода
                safe = segment_safe(
                    (x, y),
                    look,
                    now,
                    future,
                    [obstacle],
                    radius
                )

                if (
                    tracking_error > a.max_error
                    or not safe
                ):

                    rt.command()
                    route = []

                    rt.record(
                        s,
                        (0.0, 0.0),
                        route,
                        distance
                    )

                    continue

                dt = future - now

                if dt <= 0:
                    rt.command()
                    route = []
                    continue

                # Скорость вдоль рассчитанной траектории
                vx_plan = (
                    look[0] - target[0]
                ) / dt

                vy_plan = (
                    look[1] - target[1]
                ) / dt

                # Коррекция отклонения от траектории
                vx_correction = 1.5 * (
                    target[0] - x
                )

                vy_correction = 1.5 * (
                    target[1] - y
                )

                vx = vx_plan + vx_correction
                vy = vy_plan + vy_correction

            else:
                # =================================
                # ИСПРАВЛЕНИЕ:
                # ОЖИДАНИЕ НАЧАЛА МАРШРУТА
                # =================================

                # Раньше робот возвращался к центру
                # начальной ячейки карты.
                #
                # Теперь он остается на месте.
                # После начала маршрута будет
                # проверена ошибка следования.

                vx = 0.0
                vy = 0.0

                # Проверяем безопасность ожидания
                if not segment_safe(
                    (x, y),
                    (x, y),
                    now,
                    scheduled.start,
                    [obstacle],
                    radius
                ):

                    rt.command()
                    route = []

                    rt.record(
                        s,
                        (0.0, 0.0),
                        route,
                        distance
                    )

                    continue

        # Отправка команд через watchdog
        cmd = rt.command(vx, vy, yaw)

        # Сохранение результатов
        rt.record(
            s,
            cmd,
            route,
            distance
        )

        time.sleep(0.05)

    rt.status = 'timeout_or_interrupted'


if __name__ == '__main__':
    run_main(experiment, 3)
