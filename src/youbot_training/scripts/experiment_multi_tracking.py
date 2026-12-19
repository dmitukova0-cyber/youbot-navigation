"""ROS adapter for per-object experimental forecasts and visualization."""

import math
import time

import tf2_ros

from geometry_msgs.msg import PoseArray

from experiment_common import (
    EVALUATION_HORIZONS, force_rows, physical_geometry, potential_parameters,
    selected_method, write_kalman_diagnostics,
)
from youbot_training.prediction import PotentialForcePredictor
from youbot_training.replanning import bounded_prediction
from youbot_training.scenes import disc_observed_clear
from youbot_training.tracks import TrackSet


FORECAST_AFTER_MEASUREMENT = 3.


class MultiTracking:
    """Обрабатывает кадры LiDAR, хранит отдельные прогнозы и не забудет потерянный объект."""

    def __init__(self, rt):
        self.rt = rt
        self.manager = TrackSet(rt.a.process_noise, max(rt.a.noise_std**2, .02**2), rt.a.max_measurement_gap)
        self.model = PotentialForcePredictor(**potential_parameters(rt.a))
        self.static = physical_geometry(rt.a)
        self.method = selected_method(rt.a)
        self.preference = rt.a.preferred_velocity
        self.entry = None
        self.accepted_frame = None
        self.stamp = None
        self.cache = {}
        self.force_samples = {}
        self.clear_count = {}
        self.clear_stamp = None
        self.status = 'LOST'
        self.last_track_status = {}
        self.track_transitions = {}
        rt.subs.append(rt.rospy.Subscriber('/experiment/detections',PoseArray,self.receive,queue_size=5))

    def receive(self, message):
        """Запоминает только последнюю доставку LiDAR вместе с настенным временем."""
        self.entry = message,time.monotonic()

    def update(self, now):
        """Проверяет свежесть кадра и обновляет все ассоциированные измерения."""
        self.now = now
        self.input_issue = None
        entry = self.entry
        if entry is not None and entry[0].header.stamp.to_sec() > now:
            # Новый скан может прийти уже после снимка одометрии.
            entry = self.accepted_frame
        if entry is None:
            self.input_issue = 'detection_waiting_for_clock' if self.entry is not None else 'detection_missing'
            return False
        msg,received = entry
        stamp = msg.header.stamp.to_sec()
        if msg.header.frame_id != self.rt.a.frame:
            self.input_issue = 'detection_frame'
            return False
        if not 0<stamp<=now:
            self.input_issue = 'detection_waiting_for_clock'
            return False
        if now-stamp>self.rt.a.timeout or time.monotonic()-received>self.rt.a.timeout:
            self.input_issue = 'detection_stale'
            return False
        if self.manager.stamp is None or stamp > self.manager.stamp:
            self.accepted_frame = entry
            points = [(p.position.x,p.position.y) for p in msg.poses]
            started = time.perf_counter()
            diagnostics = {} if getattr(self.rt.a,'diagnostics',False) else None
            self.manager.update(stamp,points,diagnostics=diagnostics)
            for track_id in self.cache.keys()-self.manager.tracks.keys():
                del self.cache[track_id]
                self.force_samples.pop(track_id,None)
            self.stamp = stamp if self.manager.tracks else None
            for track in self.manager.tracks.values():
                if track.stamp == stamp:
                    self.clear_count.pop(track.id,None)
            self.record_measurements(stamp,time.perf_counter()-started,diagnostics)
            if len(self.manager.tracks) == 1:
                track = next(iter(self.manager.tracks.values()))
                route = self.full(track)
                samples = [sample for sample in route.samples if sample[0] < track.stamp+3.]
                samples.append((track.stamp+3.,*route.at(track.stamp+3.)))
                self.rt.publish_path('prediction',samples)
            self.publish(stamp)
        statuses = [track.status(now) for track in self.manager.tracks.values()]
        status = ('TRACKING' if 'TRACKING' in statuses else
                  'PREDICTING' if 'PREDICTING' in statuses else 'LOST')
        if not statuses:
            status = 'OBSERVED_CLEAR'
        if status != self.status:
            self.rt.rospy.loginfo('Multi-object tracking: %s -> %s',self.status,status)
        self.status = status
        for track in self.manager.tracks.values():
            current = track.status(now)
            if self.last_track_status.get(track.id) != current:
                self.rt.log.row('track_status',time=now,track_id=track.id,status=current,
                                last_measurement=track.stamp,margin=self.prediction_margin(track,now))
                self.last_track_status[track.id] = current
                self.track_transitions.setdefault(track.id,set()).add(current)
        return True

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
        """Даёт планировщику общий горизонт для всех объектов с индивидуальным запасом."""
        return list(self.by_id(end).values())

    def by_id(self, end):
        return {track.id:self.route(track,end) for track in self.manager.tracks.values()}

    def prediction_margin(self,track,now):
        age = max(0.,now-track.stamp)
        if age <= .5:
            return 0.
        # Grow the uncertainty continuously from the last fresh-frame allowance.
        initial = track.filter.position_uncertainty(.65)
        current = track.filter.position_uncertainty(min(age,FORECAST_AFTER_MEASUREMENT)+.15)
        return min(.6,max(0.,3.*(current-initial)))

    def route(self, track, end):
        """Continue the selected cached prediction when new object measurements stop."""
        route = self.full(track)
        if track.status(self.now) != 'TRACKING':
            return bounded_prediction(route,self.now,track.stamp+FORECAST_AFTER_MEASUREMENT,
                                      end,self.prediction_margin(track,self.now))
        if end > route.end:
            return track.future(track.stamp,end,self.method,self.model,self.static,self.preference)
        return route

    def ghost_center(self, track, now):
        """Center of the latest prediction, including its bounded fallback."""
        return self.full(track).at(min(now,track.stamp+FORECAST_AFTER_MEASUREMENT))

    def release_visible_tracks(self, now, entry, buffer):
        """Снимает потерянную область после трёх новых сканов через её полный диаметр."""
        if entry is None:
            return
        scan,received = entry
        stamp = scan.header.stamp.to_sec()
        if (stamp == self.clear_stamp or not 0. <= now-stamp <= .3 or
                time.monotonic()-received > .3):
            return
        targets = [track for track in self.manager.tracks.values()
                   if track.confirmed and track.status(now) == 'LOST']
        if not targets:
            return
        try:
            tf = buffer.lookup_transform(self.rt.a.frame,scan.header.frame_id,scan.header.stamp,
                                         self.rt.rospy.Duration(0.)).transform
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return
        self.clear_stamp = stamp
        q = tf.rotation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        origin = tf.translation.x,tf.translation.y
        for track in targets:
            visible_radius = self.rt.a.object_radius+self.prediction_margin(track,now)
            clear = disc_observed_clear(self.ghost_center(track,now),visible_radius,origin,yaw,
                                        scan.angle_min,scan.angle_increment,scan.ranges,scan.range_max)
            count = self.clear_count.get(track.id,0)+1 if clear else 0
            self.clear_count[track.id] = count
            if count >= 3:
                # Область подтверждена свободной. Старый ID больше не участвует в ассоциации.
                self.manager.tracks.pop(track.id)
                self.cache.pop(track.id,None)
                self.force_samples.pop(track.id,None)
                self.clear_count.pop(track.id,None)
                self.last_track_status.pop(track.id,None)
                self.rt.log.row('track_status',time=now,track_id=track.id,status='OBSERVED_CLEAR',
                                last_measurement=track.stamp,margin=0.)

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

    def publish(self, stamp):
        """Отображает оба предиктора, сохраняя выбор планировщика."""
        if not self.rt.track_display.subscribed():
            return
        objects = []
        for track in self.manager.tracks.values():
            state,_ = track.state_at(stamp)
            futures = {method:track.future(stamp,stamp+4.,method,self.model,self.static,self.preference).samples
                       for method in ('kalman','potential')}
            measurement = track.measurement if track.stamp == stamp else None
            if self.method in futures and track.status(stamp) != 'TRACKING':
                futures[self.method] = self.route(track,self.now+4.).samples
            objects.append((track.id,state,measurement,track.status(stamp),futures,
                            self.prediction_margin(track,stamp)))
        if self.force_samples:
            forces = {track.id:self.force_samples[track.id] for track in self.manager.tracks.values()
                      if track.stamp==stamp and track.id in self.force_samples}
            self.rt.track_display.publish(stamp,objects,forces=forces)
        else:
            self.rt.track_display.publish(stamp,objects)
