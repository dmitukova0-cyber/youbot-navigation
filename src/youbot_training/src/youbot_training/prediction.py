"""Constant velocity Kalman model. Noise parameters are variances."""
import math
import numpy as np

class KalmanCV:
    def __init__(self, process_noise=0.1, measurement_noise=0.0025):
        if not all(math.isfinite(v) for v in (process_noise, measurement_noise)) or process_noise < 0 or measurement_noise <= 0:
            raise ValueError("noise variances must be finite; Q >= 0, R > 0")
        self.q, self.r = process_noise, measurement_noise
        self.x = None
        self.P = None
        self.H = np.array([[1.,0.,0.,0.], [0.,1.,0.,0.]])

    def update(self, position, dt=None):
        z = np.asarray(position, dtype=float)
        if z.shape != (2,) or not np.isfinite(z).all():
            raise ValueError("finite 2D position required")
        if self.x is None:
            self.x = np.array([z[0], z[1], 0., 0.])
            self.P = np.diag([self.r, self.r, 1., 1.])
            return self.x.copy()
        if dt is None or not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        F = np.eye(4)
        F[0,2] = F[1,3] = dt
        G = np.array([[dt*dt/2,0], [0,dt*dt/2], [dt,0], [0,dt]])
        Q = self.q * G @ G.T
        xp = F @ self.x
        Pp = F @ self.P @ F.T + Q
        S = self.H @ Pp @ self.H.T + self.r * np.eye(2)
        K = np.linalg.solve(S, self.H @ Pp).T
        self.x = xp + K @ (z - self.H @ xp)
        # Joseph form is algebraically equivalent but preserves PSD numerically.
        A = np.eye(4) - K @ self.H
        self.P = A @ Pp @ A.T + self.r * K @ K.T
        self.P = (self.P + self.P.T) / 2
        return self.x.copy()
