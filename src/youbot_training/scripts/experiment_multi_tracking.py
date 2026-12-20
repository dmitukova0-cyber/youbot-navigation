"""ROS adapter for per-object experimental forecasts and visualization."""

import time

from geometry_msgs.msg import PoseArray

from experiment_common import (
    EVALUATION_HORIZONS, force_rows, physical_geometry, potential_parameters,
    selected_method, write_kalman_diagnostics,
)
from youbot_training.prediction import PotentialForcePredictor
from youbot_training.tracks import TrackSet


DISPLAY_HORIZON = 3.


class MultiTracking:
    """Обрабатывает кадры LiDAR и прогнозирует движение актуальных треков."""

    def __init__(self, rt):
        self.rt = rt
        self.manager = TrackSet(rt.a.process_noise, max(rt.a.noise_std**2, .02**2), rt.a.max_measurement_gap)
        self.model = PotentialForcePredictor(**potential_parameters(rt.a))
        self.static = physical_geometry(rt.a)
        self.method = selected_method(rt.a)
        self.preference = rt.a.preferred_velocity
        self.entry = None
        self.accepted_frame = None
        self.cache = {}
        self.force_samples = {}
        self.status = 'LOST'
        self.track_transitions = {}
        rt.subs.append(rt.rospy.Subscriber('/experiment/detections',PoseArray,self.receive,queue_size=5))

    def receive(self, message):
        """Запоминает только последнюю доставку LiDAR вместе с настенным временем."""
        self.entry = message,time.monotonic()

    def fresh_frame(self, now):
        self.input_issue = None
        entry = self.entry
        if entry is not None and entry[0].header.stamp.to_sec() > now:
            # Новый скан может прийти уже после снимка одометрии.
            entry = self.accepted_frame
        if entry is None:
            self.input_issue = 'detection_waiting_for_clock' if self.entry is not None else 'detection_missing'
            return None
        msg,received = entry
        stamp = msg.header.stamp.to_sec()
        if msg.header.frame_id != self.rt.a.frame:
            self.input_issue = 'detection_frame'
        elif not 0<stamp<=now:
            self.input_issue = 'detection_waiting_for_clock'
        elif now-stamp>self.rt.a.timeout or time.monotonic()-received>self.rt.a.timeout:
            self.input_issue = 'detection_stale'
        return entry if self.input_issue is None else None

    def expire(self, stamp):
        for key,track in tuple(self.manager.tracks.items()):
            if track.status(stamp)!='TRACKING':
                del self.manager.tracks[key]

    def log_status(self, track, status, now, reason=None):
        self.rt.log.row('track_status',time=now,track_id=track.id,status=status,
                        last_measurement=track.stamp,margin=0.,reason=reason)
        self.track_transitions.setdefault(track.id,set()).add(status)

    def update(self, now):
        """Отбрасывает просроченные треки до ассоциации и выдачи прогнозов."""
        entry = self.fresh_frame(now)
        previous = dict(self.manager.tracks)
        new_frame = False
        if entry is not None:
            msg,_ = entry
            stamp = msg.header.stamp.to_sec()
            new_frame = self.manager.stamp is None or stamp>self.manager.stamp
            if new_frame:
                self.expire(stamp)
                self.accepted_frame = entry
                points = [(p.position.x,p.position.y) for p in msg.poses]
                started = time.perf_counter()
                diagnostics = {} if getattr(self.rt.a,'diagnostics',False) else None
                self.manager.update(stamp,points,diagnostics=diagnostics)
                self.record_measurements(stamp,time.perf_counter()-started,diagnostics)
                previous.update(self.manager.tracks)
        self.expire(now)
        removed = previous.keys()-self.manager.tracks.keys()
        for key in sorted(removed):
            track = previous[key]
            self.cache.pop(key,None)
            self.force_samples.pop(key,None)
            if track.status(now)!='TRACKING':
                self.log_status(track,'LOST',now,'measurement_expired')
            else:
                self.log_status(track,'DISCARDED',now,'unconfirmed')
        for key,track in self.manager.tracks.items():
            if key not in self.track_transitions:
                self.log_status(track,'TRACKING',now)
        status = 'TRACKING' if self.manager.tracks else ('OBSERVED_CLEAR' if entry is not None else 'LOST')
        if status != self.status:
            self.rt.rospy.loginfo('Multi-object tracking: %s -> %s',self.status,status)
        self.status = status
        if new_frame or removed:
            samples = []
            if len(self.manager.tracks)==1:
                track = next(iter(self.manager.tracks.values()))
                route = self.full(track)
                target = track.stamp+DISPLAY_HORIZON
                samples = [sample for sample in route.samples if sample[0]<target]
                samples.append((target,*route.at(target)))
            self.rt.publish_path('prediction',samples)
            self.publish(now,removed=removed)
        return entry is not None

    def full(self, track):
        """Кэширует один длинный прогноз каждой подтверждённой оценки."""
        entry = self.cache.get(track.id)
        if entry and entry[0] == track.stamp:
            return entry[1]
        span = max(8.,self.rt.a.horizon)+max(3.,self.rt.a.lead)+1.2
        started = time.perf_counter()
        samples = [] if getattr(self.rt.a,'diagnostics',False) and self.method == 'potential' else None
        route = track.future(track.stamp,track.stamp+span,self.method,self.model,self.static,self.preference,
                             diagnostics=None if samples is None else samples.append)
        seconds = time.perf_counter()-started
        if samples:
            self.force_samples[track.id] = samples[0]
            self.rt.log.rows('potential_forces',force_rows(track.stamp,track.id,samples))
        self.cache[track.id] = track.stamp,route
        self.rt.log.row('prediction_timing',time=track.stamp,track_id=track.id,
                        seconds=seconds,prediction_method=self.method,
                        coverage_seconds=span,samples=len(route.samples))
        return route

    def trajectories(self, end):
        """Возвращает только прогнозы треков со свежими измерениями."""
        return list(self.by_id(end).values())

    def by_id(self, end):
        forecasts = {}
        for track in self.manager.tracks.values():
            route = self.full(track)
            if end>route.end:
                route = track.future(track.stamp,end,self.method,self.model,self.static,self.preference)
            forecasts[track.id] = route
        return forecasts

    def record_measurements(self, stamp, seconds, diagnostics=None):
        """Регистрирует измерения и ошибки горизонтов по анонимным ID."""
        for track in self.manager.tracks.values():
            if track.stamp != stamp:
                continue
            if diagnostics is not None and track.id in diagnostics:
                write_kalman_diagnostics(self.rt.log,stamp,track.id,diagnostics[track.id])
            self.rt.tracking_updates += 1
            x,y,vx,vy = track.state
            mx,my = track.measurement
            self.rt.log.row('tracking',time=stamp,track_id=track.id,measured_x=mx,measured_y=my,
                            estimated_x=x,estimated_y=y,vx=vx,vy=vy,seconds=seconds,confirmed=track.confirmed)
            route = self.full(track)
            for horizon in (*EVALUATION_HORIZONS,5.,8.):
                target = stamp+horizon
                if target <= route.end:
                    px,py = route.at(target)
                    self.rt.log.row('predictions',time=stamp,track_id=track.id,target_time=target,
                                    horizon=horizon,x=px,y=py,prediction_method=self.method)

    def publish(self, stamp, *, removed):
        """Отображает актуальные треки и отзывает маркеры удалённых объектов."""
        if not self.rt.track_display.subscribed():
            return
        objects = []
        for track in self.manager.tracks.values():
            state,_ = track.state_at(stamp)
            futures = {method:track.future(stamp,stamp+4.,method,self.model,self.static,self.preference).samples
                       for method in ('kalman','potential')}
            measurement = track.measurement if track.stamp==self.manager.stamp else None
            objects.append((track.id,state,measurement,'TRACKING',futures,0.))
        forces = {track.id:self.force_samples[track.id] for track in self.manager.tracks.values()
                  if track.stamp==self.manager.stamp and track.id in self.force_samples}
        self.rt.track_display.publish(stamp,objects,forces=forces,removed=removed)
