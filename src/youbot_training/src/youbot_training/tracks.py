"""Globally associated LiDAR tracks with independent Kalman state and prediction."""

from collections import deque
import math

import numpy as np

from .planning import Trajectory
from .prediction import KalmanCV, preferred_velocity


def associate(costs):
    """Глобальное сопоставление венгерским методом с допустимыми пропусками."""
    count = len(costs)
    if not count or not costs[0]:
        return []
    width = len(costs[0])
    finite = [v for row in costs for v in row if math.isfinite(v)]
    missed = (count+1)*max(1., max(finite, default=0.))
    matrix = [[v if math.isfinite(v) else 2*missed for v in row]+[missed]*count
              for row in costs]
    columns = width+count
    u, v = [0.]*(count+1), [0.]*(columns+1)
    owner, previous = [0]*(columns+1), [0]*(columns+1)
    for row in range(1, count+1):
        owner[0] = row
        j = 0
        remaining = [math.inf]*(columns+1)
        used = [False]*(columns+1)
        while True:
            used[j] = True
            i = owner[j]
            delta, target = math.inf, 0
            for k in range(1, columns+1):
                if used[k]:
                    continue
                reduced = matrix[i-1][k-1]-u[i]-v[k]
                if reduced < remaining[k]:
                    remaining[k], previous[k] = reduced, j
                if remaining[k] < delta:
                    delta, target = remaining[k], k
            for k in range(columns+1):
                if used[k]:
                    u[owner[k]] += delta
                    v[k] -= delta
                else:
                    remaining[k] -= delta
            j = target
            if owner[j] == 0:
                break
        while j:
            k = previous[j]
            owner[j] = owner[k]
            j = k
    return sorted((owner[j]-1,j-1) for j in range(1,width+1)
                  if owner[j] and math.isfinite(costs[owner[j]-1][j-1]))


def fit_box_center(points, origin, side, first_blocked=False, last_blocked=False):
    """Оценивает центр по наблюдаемой грани и краям кластера квадратного тела."""
    center = []
    for axis, sensor in enumerate(origin):
        values = [p[axis] for p in points]
        low, high = min(values), max(values)
        mid = (low+high)/2
        # У наблюдаемой грани есть лучи с почти одинаковой координатой.
        near = low if mid >= sensor else high
        face = [p[1-axis] for p in points if abs(p[axis]-near) <= .012]
        if len(face) >= 2 and max(face)-min(face) > .055:
            value = near+math.copysign(side/2, mid-sensor)
        elif high-low >= side-.035:
            value = mid
        elif first_blocked != last_blocked:
            visible = values[-1] if first_blocked else values[0]
            other = values[0] if first_blocked else values[-1]
            value = visible-math.copysign(side/2, visible-other)
        else:
            value = mid
        # Центр обязан накрывать все фактически измеренные точки с учётом шума.
        center.append(min(low+side/2+.015, max(high-side/2-.015, value)))
    return tuple(center)


class Track:
    """Хранит последнее измерение, ковариацию и историю одного объекта."""

    def __init__(self, track_id, q, r, stamp, point, max_gap=1., *, diagnostics=None):
        self.id = track_id
        self.q,self.r = q,r
        self.max_gap = max_gap
        self.filter = KalmanCV(q,r)
        self.state = self.filter.update(point,diagnostics=diagnostics)
        self.stamp = stamp
        self.measurement = point
        self.velocities = deque(maxlen=5)
        self.positions = deque([(stamp,point)],maxlen=8)
        self.confirmations = 1
        self.confirmed = False

    def observe(self, stamp, point, *, diagnostics=None):
        """Обновляет существующий ID в момент ассоциированного измерения."""
        dt = stamp-self.stamp
        if dt > self.max_gap:
            self.filter = KalmanCV(self.q,self.r)
            self.velocities.clear()
            self.positions.clear()
            self.state = self.filter.update(point,diagnostics=diagnostics)
        else:
            self.state = self.filter.update(point,dt,diagnostics=diagnostics)
            self.velocities.append(self.state[2:].copy())
        self.stamp, self.measurement = stamp, point
        self.positions.append((stamp,point))
        self.confirmations = self.confirmations+1 if dt <= .25 else 1
        if self.confirmations >= 4:
            self.confirmed = True

    def moving(self):
        '''Требует измеримого смещения прежде, чем прогнозировать движение.'''
        if len(self.positions) < 3 or math.hypot(*self.state[2:]) < .025:
            return False
        t0,p = self.positions[0]
        t1,q = self.positions[-1]
        return t1-t0 >= .15 and math.hypot(q[0]-p[0],q[1]-p[1]) >= max(.035,2*math.sqrt(self.r))

    def state_at(self, now):
        """Экстраполирует потерянный трек до последнего надёжного горизонта."""
        return self.filter.forecast(min(max(0.,now-self.stamp),1.))

    def status(self, now):
        """Различает подтверждённое положение, краткую потерю и потерянный трек."""
        age = max(0.,now-self.stamp)
        if age <= .5:
            return 'TRACKING'
        if age <= 1. and self.filter.position_uncertainty(age) <= .2:
            return 'PREDICTING'
        return 'LOST'

    def margin(self, now):
        """Увеличивает защитный радиус при пропусках, сохраняя занятость после потери."""
        status = self.status(now)
        if status == 'TRACKING':
            return 0.
        if status == 'LOST':
            return .6
        return 3.*self.filter.position_uncertainty(now-self.stamp+.15)

    def future(self, now, end, method, model, obstacles, preference, *, diagnostics=None):
        """Формирует прогноз к общему времени окончания плана."""
        state,covariance = self.state_at(now)
        if self.status(now) == 'TRACKING':
            state,covariance = self.state, self.filter.P
            anchor = self.stamp
        else:
            anchor = now
        x,y,vx,vy = state
        if (self.status(now) == 'LOST' or method == 'stationary'
                or not self.confirmed or not self.moving()):
            samples = [(anchor,x,y),(end,x,y)]
        elif method == 'potential':
            desired = preferred_velocity(state[2:], self.velocities, preference)
            samples = model.predict(state,anchor,end-anchor,obstacles,desired,diagnostics=diagnostics)
        else:
            samples = [(anchor,x,y),(end,x+vx*(end-anchor),y+vy*(end-anchor))]
        return Trajectory(samples, margin=self.margin(now))


class TrackSet:
    """Ассоциирует кластеры по воротам положения и ковариации, сохраняя ID."""

    def __init__(self, q, r, max_gap=1.):
        self.q,self.r = q,r
        self.max_gap = max_gap
        self.tracks = {}
        self.stamp = None
        self.next_id = 1
        self.seen_confirmed = False

    def update(self, stamp, points, *, diagnostics=None):
        """Обрабатывает один хронологически новый кадр детектора."""
        if (not math.isfinite(stamp) or stamp <= 0. or
                (self.stamp is not None and stamp <= self.stamp)):
            return False
        points = sorted(tuple(p) for p in points if len(p)==2 and all(map(math.isfinite,p)))
        self.stamp = stamp
        self.tracks = {key:track for key,track in self.tracks.items()
                       if track.confirmed or stamp-track.stamp <= .35}
        tracks = list(self.tracks.values())
        costs = []
        for track in tracks:
            estimate, covariance = track.state_at(stamp)
            age = stamp-track.stamp
            gate = min(.85, .22+.5*age)
            position_cov = covariance[:2,:2]+np.eye(2)*(self.r+.04**2)
            inv = np.linalg.inv(position_cov)
            row = []
            for point in points:
                error = np.asarray(point)-estimate[:2]
                score = float(error @ inv @ error)
                if track.status(stamp) == 'LOST':
                    score = math.hypot(*error)**2/(gate/3)**2+1.
                row.append(score if math.hypot(*error) <= gate and score <= 20. else math.inf)
            costs.append(row)
        matched = set()
        for i,j in associate(costs):
            tracks[i].observe(stamp,points[j],diagnostics=None if diagnostics is None else diagnostics.setdefault(tracks[i].id,{}))
            self.seen_confirmed |= tracks[i].confirmed
            matched.add(j)
        for j,point in enumerate(points):
            if j not in matched:
                self.tracks[self.next_id] = Track(self.next_id,self.q,self.r,stamp,point,self.max_gap,
                                                  diagnostics=None if diagnostics is None else diagnostics.setdefault(self.next_id,{}))
                self.next_id += 1
        return True
