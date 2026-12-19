
"""Constant velocity Kalman model."""

import math
import numpy as np


class KalmanCV:

    def __init__(
        self,
        process_noise=0.1,
        measurement_noise=0.0025
    ):

        if (
            not all(
                math.isfinite(v)
                for v in (
                    process_noise,
                    measurement_noise
                )
            )
            or process_noise < 0
            or measurement_noise <= 0
        ):
            raise ValueError(
                "noise variances must be finite; "
                "Q >= 0, R > 0"
            )

        self.q = process_noise
        self.r = measurement_noise

        self.x = None
        self.P = None

        self.H = np.array([
            [1., 0., 0., 0.],
            [0., 1., 0., 0.]
        ])

    # =====================================
    # ПРОВЕРКА ИЗМЕРЕНИЯ
    # =====================================

    @staticmethod
    def validate_position(position):

        z = np.asarray(position, dtype=float)

        if (
            z.shape != (2,)
            or not np.isfinite(z).all()
        ):
            raise ValueError(
                "finite 2D position required"
            )

        return z

    # =====================================
    # ИНИЦИАЛИЗАЦИЯ
    # =====================================

    def initialize(self, position):

        z = self.validate_position(position)

        self.x = np.array([
            z[0],
            z[1],
            0.,
            0.
        ])

        self.P = np.diag([
            self.r,
            self.r,
            1.,
            1.
        ])

        return self.x.copy()

    # =====================================
    # МАТРИЦЫ МОДЕЛИ ДВИЖЕНИЯ
    # =====================================

    def transition(self, dt):

        if (
            not math.isfinite(dt)
            or dt < 0
        ):
            raise ValueError(
                "dt must be finite and nonnegative"
            )

        F = np.eye(4)

        F[0, 2] = dt
        F[1, 3] = dt

        G = np.array([
            [dt * dt / 2, 0.],
            [0., dt * dt / 2],
            [dt, 0.],
            [0., dt]
        ])

        Q = self.q * G @ G.T

        return F, Q

    # =====================================
    # ПРОГНОЗ БЕЗ ИЗМЕНЕНИЯ СОСТОЯНИЯ
    # =====================================

    def forecast(self, dt):

        if self.x is None:
            raise RuntimeError(
                "Kalman filter is not initialized"
            )

        F, Q = self.transition(dt)

        xp = F @ self.x

        Pp = F @ self.P @ F.T + Q

        Pp = (Pp + Pp.T) / 2

        return xp, Pp

    # =====================================
    # ПРОГНОЗ С ОБНОВЛЕНИЕМ СОСТОЯНИЯ
    # =====================================

    def predict(self, dt, *, diagnostics=None):

        self.x, self.P = self.forecast(dt)
        if diagnostics is not None:
            diagnostics.update(state_prior=self.x.tolist(),p_prior=self.P.tolist())
        return self.x.copy()

    # =====================================
    # КОРРЕКЦИЯ ПО ИЗМЕРЕНИЮ
    # =====================================

    def correct(self, position, *, diagnostics=None):

        z = self.validate_position(position)

        if self.x is None:
            estimate = self.initialize(z)
            if diagnostics is not None:
                diagnostics.update(state_prior=None,p_prior=None,gain=None,innovation=None,
                                   state_posterior=estimate.tolist(),p_posterior=self.P.tolist())
            return estimate

        R = self.r * np.eye(2)

        S = (
            self.H
            @ self.P
            @ self.H.T
            + R
        )

        K = np.linalg.solve(
            S,
            self.H @ self.P
        ).T

        innovation = z - self.H @ self.x
        if diagnostics is not None:
            diagnostics.update(state_prior=self.x.tolist(),p_prior=self.P.tolist(),
                               gain=K.tolist(),innovation=innovation.tolist())

        self.x = self.x + K @ innovation

        # Форма Джозефа
        A = np.eye(4) - K @ self.H

        self.P = (
            A @ self.P @ A.T
            + K @ R @ K.T
        )

        self.P = (
            self.P + self.P.T
        ) / 2

        if diagnostics is not None:
            diagnostics.update(state_posterior=self.x.tolist(),p_posterior=self.P.tolist())
        return self.x.copy()

    # =====================================
    # ПОЛНЫЙ ЦИКЛ ФИЛЬТРАЦИИ
    # =====================================

    def update(self, position, dt=None, *, diagnostics=None):

        z = self.validate_position(position)

        if self.x is None:
            return self.correct(z,diagnostics=diagnostics)

        if (
            dt is None
            or not math.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError(
                "dt must be finite and positive"
            )

        self.predict(dt)

        return self.correct(z,diagnostics=diagnostics)

    # =====================================
    # НЕОПРЕДЕЛЁННОСТЬ КООРДИНАТ
    # =====================================

    def position_uncertainty(self, dt=0.):

        _, Pp = self.forecast(dt)

        P_position = Pp[:2, :2]

        eigenvalues = np.linalg.eigvalsh(
            P_position
        )

        sigma = math.sqrt(
            max(
                0.,
                float(eigenvalues[-1])
            )
        )

        return sigma


# Общие значения для автономной модели, ROS и экспериментальных скриптов.
POTENTIAL_DEFAULTS = dict(
    prediction_step=.2, repulsive_gain=.008, influence_distance=.75,
    relaxation_time=.8, max_object_speed=.8, max_object_acceleration=1.,
    object_radius=.3,
)


class StaticObstacles:
    """Физические прямоугольники, сгруппированные по связным препятствиям."""

    def __init__(self, components=(), origin=(0., 0.), yaw=0.):
        self.components = tuple(tuple(tuple(box) for box in group) for group in components)
        self.origin = tuple(KalmanCV.validate_position(origin))
        if not math.isfinite(yaw):
            raise ValueError('invalid map yaw')
        self.cos, self.sin = math.cos(yaw), math.sin(yaw)
        for group in self.components:
            if not group or any(
                len(box) != 4 or not all(math.isfinite(v) for v in box)
                or box[0] >= box[2] or box[1] >= box[3] for box in group
            ):
                raise ValueError('invalid static obstacle')

    @classmethod
    def from_grid(cls, width, height, resolution, data, origin, yaw=0.):
        """Объединяет соседние занятые клетки карты с исходным разрешением."""
        if (width <= 0 or height <= 0 or len(data) != width*height
                or not math.isfinite(resolution) or resolution <= 0.):
            raise ValueError('invalid occupancy grid')
        occupied = {(i%width, i//width) for i, value in enumerate(data) if value >= 50}
        components = []
        for seed in sorted(occupied):
            if seed not in occupied:
                continue
            pending = [seed]
            occupied.remove(seed)
            group_rows = {}
            while pending:
                x, y = pending.pop()
                group_rows.setdefault(y, []).append(x)
                for cell in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if cell in occupied:
                        occupied.remove(cell)
                        pending.append(cell)
            # Уплотняем клетки в непрерывные интервалы каждой строки.
            boxes = []
            for y, xs in sorted(group_rows.items()):
                xs.sort()
                start = previous = xs[0]
                for x in xs[1:]:
                    if x != previous+1:
                        boxes.append((start, y, previous+1, y+1))
                        start = x
                    previous = x
                boxes.append((start, y, previous+1, y+1))
            components.append([tuple(v*resolution for v in box) for box in boxes])
        return cls(components, origin, yaw)

    def distances(self, point):
        """Возвращает расстояние до каждого тела и единичную нормаль наружу."""
        dx, dy = point[0]-self.origin[0], point[1]-self.origin[1]
        c, s = self.cos, self.sin
        x, y = c*dx+s*dy, -s*dx+c*dy
        for group in self.components:
            closest = (math.inf, 0., 0.)
            for xmin, ymin, xmax, ymax in group:
                ux = x-min(max(x, xmin), xmax)
                uy = y-min(max(y, ymin), ymax)
                distance = math.hypot(ux, uy)
                if distance == 0.:
                    # Нормаль к ближайшей стороне, если оценка уже внутри.
                    depth, nx, ny = min((x-xmin, -1., 0.), (xmax-x, 1., 0.),
                                        (y-ymin, 0., -1.), (ymax-y, 0., 1.))
                    candidate = (-depth, nx, ny)
                else:
                    candidate = (distance, ux/distance, uy/distance)
                if candidate[0] < closest[0]:
                    closest = candidate
            d, nx, ny = closest
            yield d, c*nx-s*ny, s*nx+c*ny

    def clearance(self, point):
        """Расстояние от центра объекта до ближайшего известного тела."""
        return min((d for d, _, _ in self.distances(point)), default=math.inf)


def preferred_velocity(current, velocities, method):
    """Использует текущую или среднюю скорость из принятых оценок фильтра."""
    if method == 'current' or not len(velocities):
        return current
    if method == 'mean':
        return np.mean(velocities, axis=0)
    raise ValueError('invalid preferred velocity method')


class PotentialForcePredictor:
    """Полунеявное интегрирование движения объекта с единичной массой."""

    def __init__(self, **parameters):
        unknown = parameters.keys() - POTENTIAL_DEFAULTS.keys()
        if unknown:
            raise ValueError('unknown potential parameters: '+', '.join(sorted(unknown)))
        for key, value in dict(POTENTIAL_DEFAULTS, **parameters).items():
            value = float(value)
            if (not math.isfinite(value) or value < 0.
                    or (value == 0. and key not in ('object_radius', 'repulsive_gain'))):
                raise ValueError('invalid '+key)
            setattr(self, key, value)

    @staticmethod
    def limit(x, y, magnitude):
        """Ограничивает евклидову норму вектора."""
        length = math.hypot(x, y)
        if not math.isfinite(length):
            raise ValueError('nonfinite motion vector')
        if length > magnitude:
            return x/length*magnitude, y/length*magnitude
        return x, y

    def repulsion(self, point, obstacles, *, components=None):
        """Отрицательный градиент потенциала по зазору от оболочки объекта."""
        ax = ay = 0.
        if obstacles is None or self.repulsive_gain == 0.:
            return ax, ay
        d0 = self.influence_distance
        for source,(distance,nx,ny) in enumerate(obstacles.distances(point),1):
            gap = distance-self.object_radius
            if gap < d0:
                d = max(gap, .02*d0, 1e-6)
                if d >= d0:
                    continue
                strength = self.repulsive_gain*((d0-d)/d0)/d/d/d
                # Конечное ускорение вблизи поверхности, включая пересечение.
                strength = min(strength, self.max_object_acceleration)
                ax += nx*strength
                ay += ny*strength
                if components is not None:
                    components.append(dict(source=source,gap=gap,normal=(nx,ny),
                                           source_position=(point[0]-distance*nx,point[1]-distance*ny),
                                           acceleration=(nx*strength,ny*strength)))
        return ax, ay

    def segment_clear(self, obstacles, start, end, clearance, end_clearance):
        """Сертифицирует весь отрезок через нижнюю оценку расстояния."""
        length = math.hypot(end[0]-start[0], end[1]-start[1])
        if min(clearance, end_clearance) < self.object_radius:
            return False
        if clearance+end_clearance-length >= 2*self.object_radius:
            return True
        if length <= 1e-5:
            return False
        middle = ((start[0]+end[0])*.5, (start[1]+end[1])*.5)
        dm = obstacles.clearance(middle)
        return (self.segment_clear(obstacles, start, middle, clearance, dm)
                and self.segment_clear(obstacles, middle, end, dm, end_clearance))

    def predict(self, state, stamp, horizon, obstacles=None, desired=None, *, diagnostics=None):
        """Возвращает (абсолютное время, x, y), не изменяя состояние фильтра."""
        state = tuple(map(float, state))
        if len(state) != 4 or not all(math.isfinite(v) for v in (*state, stamp, horizon)):
            raise ValueError('finite state, timestamp and horizon required')
        end = stamp+horizon
        integration_step = min(self.prediction_step, self.relaxation_time*.5)
        ratio = horizon/self.prediction_step
        if (stamp < 0. or horizon <= 0. or not math.isfinite(end) or end <= stamp
                or integration_step == 0. or horizon/integration_step > 100000):
            raise ValueError('invalid or unrepresentable prediction interval')
        x, y, vx, vy = state
        vx, vy = self.limit(vx, vy, self.max_object_speed)
        if desired is None:
            desired = vx, vy
        ux, uy = self.limit(*KalmanCV.validate_position(desired), self.max_object_speed)
        route = [(stamp, x, y)]
        clearance = obstacles.clearance((x, y)) if obstacles is not None else math.inf
        # При исходном пересечении сохраняем измеренную оценку. При покое
        # без предпочтительного движения модель не создаёт движение.
        stopped = clearance < self.object_radius or (vx == vy == ux == uy == 0.)
        elapsed = 0.
        for i in range(1, math.ceil(ratio)+1):
            t = min(i*self.prediction_step, horizon)
            # Не создаём почти совпадающие точки из-за округления float.
            if horizon-t <= 4e-16*horizon:
                t = horizon
            absolute = stamp+t
            dt = t-elapsed
            if absolute <= route[-1][0]:
                if t == horizon and len(route) > 1:
                    break
                raise ValueError('prediction step below timestamp precision')
            if not stopped:
                # На мелких подшагах восстановление скорости остаётся устойчивым.
                # При округлении t разность может быть на один ulp больше шага.
                substeps = max(1, math.ceil(dt/integration_step-1e-12))
                h = dt/substeps
                previous = (x, y)
                old_clearance = clearance
                for j in range(substeps):
                    components = [] if diagnostics is not None else None
                    ax, ay = self.repulsion((x,y),obstacles,components=components)
                    tau = self.relaxation_time
                    recovery = (ux-vx)/tau,(uy-vy)/tau
                    total = ax+recovery[0],ay+recovery[1]
                    ax, ay = self.limit(*total,self.max_object_acceleration)
                    if diagnostics is not None:
                        diagnostics(dict(target_time=stamp+elapsed+j*h,x=x,y=y,
                                         recovery=recovery,repulsion=components,
                                         total_before=total,total_after=(ax,ay)))
                    vx, vy = self.limit(vx+h*ax, vy+h*ay, self.max_object_speed)
                    nx, ny = x+h*vx, y+h*vy
                    if not all(math.isfinite(v) for v in (nx, ny)):
                        raise ValueError('nonfinite prediction')
                    if obstacles is not None:
                        distance = obstacles.clearance((nx, ny))
                        if not self.segment_clear(obstacles, (x, y), (nx, ny), clearance, distance):
                            stopped = True
                            break
                        clearance = distance
                    x, y = nx, ny
                # Планировщик интерполирует по хорде между опубликованными точками.
                if obstacles is not None and not self.segment_clear(
                        obstacles, previous, (x, y), old_clearance, clearance):
                    x, y = previous
                    stopped = True
            route.append((absolute, x, y))
            elapsed = t
            if t == horizon:
                break
        return route
