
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

    def predict(self, dt):

        self.x, self.P = self.forecast(dt)

        return self.x.copy()

    # =====================================
    # КОРРЕКЦИЯ ПО ИЗМЕРЕНИЮ
    # =====================================

    def correct(self, position):

        z = self.validate_position(position)

        if self.x is None:
            return self.initialize(z)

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

        return self.x.copy()

    # =====================================
    # ПОЛНЫЙ ЦИКЛ ФИЛЬТРАЦИИ
    # =====================================

    def update(self, position, dt=None):

        z = self.validate_position(position)

        if self.x is None:
            return self.initialize(z)

        if (
            dt is None
            or not math.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError(
                "dt must be finite and positive"
            )

        self.predict(dt)

        return self.correct(z)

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
