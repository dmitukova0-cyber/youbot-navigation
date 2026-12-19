#!/usr/bin/env python3
"""Execute a rolling Space-Time A* route using timestamped LiDAR tracks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from threading import Event

from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
import tf2_ros
from experiment_common import run_main, selected_method, static_boxes
from experiment_multi_tracking import MultiTracking
from youbot_training.scenes import ray_box, rectangles
from youbot_training.planning import (
    astar, grid_segment_free,
    space_time_astar,
    Trajectory,
    segment_safe
)


from youbot_training.motion_profile import cruise_profile
from youbot_training.real_experiment import path_error
from youbot_training.replanning import (
    handoff_anchor, initial_profile, limit_velocity, path_length, remaining_cost, require_cost_improvement,
    clear_lidar_segment, lateral_escape, matching_velocity, reverses_course, rolling_route,
    route_issue, safe_scan_turn, timed_velocity, track_relevance,
)

map_segment_free = grid_segment_free

def calculate_initial_route(grid, a, start, t0):
    started = time.perf_counter()

    cells = astar(
        grid,
        grid.cell(*start),
        grid.cell(*a.goal)
    )

    if not cells:
        return [], time.perf_counter() - started

    points = [grid.world(cell) for cell in cells]
    if len(points)>1 and map_segment_free(grid,start,points[1]):
        points.pop(0)
    points.append(tuple(a.goal))
    points = [start,*points]
    if any(not map_segment_free(grid,a,b) for a,b in zip(points,points[1:])):
        return [], time.perf_counter()-started
    limits = a.robot_acceleration,a.robot_braking
    if not a.adaptive_speed:
        vertices = [(t0+i,*point) for i,point in enumerate(points)
                    if i==0 or math.dist(points[i-1],point)>1e-8]
        route = cruise_profile(vertices,a.nominal_speed,limits)
        if len(route)>1 and not route_issue(grid,Trajectory(route),start,t0,route[-1][0]-t0,(),1.,0.):
            return route,time.perf_counter()-started
    route = initial_profile(points,t0,a.step,a.nominal_speed,limits)
    return route,time.perf_counter()-started


def calculate_route(grid, a, start, t0, obstacles, radius, cancelled=None):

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
        'prediction_start=', max((o.start for o in obstacles),default=t0),
        'prediction_end=', min((o.end for o in obstacles),default=t0+a.horizon),
        'object_now=', [o.at(t0) for o in obstacles],
        'object_after_1s=', [o.at(t0+1.0) for o in obstacles],
        flush=True
    )

    stats = {}
    cells = space_time_astar(
        grid,
        grid.cell(*start),
        grid.cell(*a.goal),
        obstacles,
        t0,
        a.step,
        speed,
        a.horizon,
        radius,
        max_expansions=50000,
        debug=True,
        stats=stats,
        cancelled=cancelled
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

        hold_until = min(t0+a.horizon,min((obj.end for obj in obstacles),default=math.inf))
        if (arrival <= hold_until and segment_safe(end[1:],a.goal,end[0],arrival,obstacles,radius)
                and segment_safe(a.goal,a.goal,arrival,hold_until,obstacles,radius)):
            route.append((arrival, *a.goal))
            print('[PLAN END] exact goal accepted', flush=True)

        else:
            print(
                '[PLAN END] exact goal rejected',
                'arrival=', arrival,
                'prediction_end=', min((o.end for o in obstacles),default=t0+a.horizon),
                flush=True
            )
            route = []
            stats['reason'] = 'exact_goal_blocked'

    return route, time.perf_counter() - started, stats


def scan_obstacles(rt,now,entry,buffer,boxes):
    """Use only a fresh, transformed scan; an empty scan is a valid observation."""
    if rt.a.mode!='gazebo' or entry is None:
        return None,'scan_missing'
    msg,received = entry
    stamp = msg.header.stamp.to_sec()
    if not (stamp>0 and -.05<=now-stamp<=.3 and 0<=time.monotonic()-received<=.3):
        return None,'scan_stale_or_future'
    if (msg.header.frame_id != 'youbot/base_laser_'+rt.a.lidar_layout+'_link'
            or not msg.ranges or not math.isfinite(msg.angle_increment)
            or msg.angle_increment<=0 or not math.isfinite(msg.angle_min)
            or not (math.isfinite(msg.range_max) and 0<=msg.range_min<msg.range_max)):
        return None,'scan_invalid'
    try:
        tf = buffer.lookup_transform(rt.a.frame,msg.header.frame_id,msg.header.stamp,
                                     rt.rospy.Duration(0.)).transform
    except (tf2_ros.LookupException,tf2_ros.ConnectivityException,tf2_ros.ExtrapolationException):
        return None,'scan_tf_unavailable'
    q = tf.rotation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    origin = tf.translation.x,tf.translation.y
    points = []
    for i,distance in enumerate(msg.ranges):
        if distance==math.inf:
            continue
        if not math.isfinite(distance) or not msg.range_min<=distance<=msg.range_max:
            return None,'scan_invalid_range'
        angle = yaw+msg.angle_min+i*msg.angle_increment
        direction = math.cos(angle),math.sin(angle)
        if not any(abs(distance-ray_box(origin,direction,box))<=.03 for box in boxes):
            points.append(tuple(p+distance*v for p,v in zip(origin,direction)))
    return tuple(points),None


@dataclass
class Search:
    number: int
    requested: float
    start: float
    anchor: tuple
    trigger: str
    changes: dict
    forecast_stamp: float
    stop: Event
    future: object
    candidate: object = None
    stats: dict = None
    seconds: float = 0.
    omitted_departing_track: bool = False
    moving_handoff: bool = False
    track_ids: tuple = ()
    requested_forecasts: tuple = ()
    requested_position: tuple = ()
    previous_plan_id: int = 0
    plan_id: int = None


class Navigation:
    """Owns the active schedule and exchanges immutable forecasts with one worker."""

    def __init__(self,rt):
        self.rt,self.a = rt,rt.a
        self.tracking = MultiTracking(rt)
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer)
        self.scan = self.map = None
        self.accepted_scan = None
        self.last_escape = -math.inf
        self.recovery_requested = False
        self.evasive_until = -math.inf
        self.boxes = rectangles(static_boxes(self.a))
        self.radius = self.a.robot_radius+self.a.object_radius+self.a.max_error
        self.motion_pub = rt.rospy.Publisher('/experiment/start_motion',Bool,queue_size=1,latch=True)
        self.status_pub = rt.rospy.Publisher('/experiment/navigation_state',String,queue_size=1,latch=True)
        rt.subs.extend([
            rt.rospy.Subscriber('/map',OccupancyGrid,self.receive_map,queue_size=1),
            rt.rospy.Subscriber('/youbot/scan_'+self.a.lidar_layout,LaserScan,self.receive_scan,queue_size=1),
        ])
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.search = None
        self.retry_with_all_tracks = False
        self.initial = self.active = None
        self.release_at = self.started = None
        self.actor_started = False
        self.number = self.accepted = self.failed = self.rejected = 0
        self.last_request = -math.inf
        self.last_forecasts,self.last_velocities,self.last_measurements = {},{},{}
        self.status = None
        self.stop_since = None
        self.stop_count = 0
        self.stop_seconds = 0.
        self.motion_limits = (self.a.robot_acceleration,self.a.robot_braking)
        self.traversal_limit = max(.65,self.a.max_speed/self.a.robot_braking+.15)
        self.handoff_lookahead = max(3.,self.a.lead)
        self.measured_speed = 0.
        self.previous_velocity = (0.,0.)
        self.previous_stamp = None
        self.turn_heading = None
        self.measured_velocity = (0.,0.)
        self.obstacle_decisions = {}
        self.departure_clearances = {}
        self.diagnostics = {}

    def receive_map(self,message):
        self.map = message

    def receive_scan(self,message):
        self.scan = message,time.monotonic()

    def map_ready(self):
        message = self.map
        if message is None or message.header.stamp.to_sec()<=0:
            return False
        info = message.info
        return (message.header.frame_id == self.a.frame
                and (info.width,info.height) == (self.rt.grid.width,self.rt.grid.height)
                and abs(info.resolution-self.rt.grid.res)<1e-6
                and math.dist((info.origin.position.x,info.origin.position.y),self.rt.grid.origin)<1e-6)

    def report(self,state,s,velocity=(0.,0.),distance=None,angular=0.):
        now = s[0]
        if state != self.status:
            self.status = state
            self.rt.rospy.loginfo('Navigation: %s (%s, %d replans)',state,selected_method(self.a),self.accepted)
        self.status_pub.publish(String(f'{state} | {selected_method(self.a)} | replans {self.accepted}'))
        self.rt.track_display.navigation(now,s[1:3],self.status,self.accepted,selected_method(self.a))
        command = self.rt.command(*velocity,s[3],angular=angular)
        self.rt.record(s,command,self.active.samples if self.active else [],distance)
        self.rt.log.row('navigation',time=now,status=state,tracking_status=self.tracking.status,
                        active_plan_id=getattr(self.rt,'active_plan_id',0),
                        search_pending=self.search is not None,
                        global_issue=self.diagnostics.get('global_issue'),
                        near_issue=self.diagnostics.get('near_issue'),
                        motion_safe=self.diagnostics.get('motion_safe'),
                        hold_safe=self.diagnostics.get('hold_safe'),
                        clear=self.diagnostics.get('clear'),
                        obstacle_count=self.diagnostics.get('obstacle_count'),
                        route_obstacle_count=self.diagnostics.get('route_obstacle_count'),
                        stop_reason=self.diagnostics.get('stop_reason',state))
        self.previous_velocity,self.previous_stamp = velocity,now
        if self.started is not None:
            if math.hypot(*command) < .01:
                if self.stop_since is None:
                    self.stop_since = now
            elif self.stop_since is not None:
                self.finish_stop(now)

    def finish_stop(self,now):
        if self.stop_since is not None:
            seconds = now-self.stop_since
            if seconds>=.3:
                self.stop_count += 1
                self.stop_seconds += seconds
                self.rt.log.row('stops',start=self.stop_since,end=now,seconds=seconds)
            self.stop_since = None

    def forecast_change(self,now,predictions):
        measured = {key:track for key,track in self.tracking.manager.tracks.items()
                    if key in predictions and track.status(now)=='TRACKING'
                    and track.stamp>self.last_measurements.get(key,0.)}
        new = measured.keys()-self.last_forecasts.keys()
        changed = set(new)
        maximum = velocity_delta = 0.
        for key in measured.keys() & self.last_forecasts.keys():
            old,updated = self.last_forecasts[key],predictions[key]
            t = now+1.5
            if max(old.start,updated.start)<=t<=min(old.end,updated.end):
                shift = math.dist(old.at(t),updated.at(t))
                maximum = max(maximum,shift)
                if shift>=self.a.forecast_change:
                    changed.add(key)
            dv = math.dist(self.last_velocities[key],measured[key].state[2:])
            velocity_delta = max(velocity_delta,dv)
            if dv>=self.a.velocity_change:
                changed.add(key)
        return dict(ids=sorted(changed),position_change=maximum,velocity_change=velocity_delta,
                    new_object=bool(new))

    def request(self,now,position,trigger,forecasts,route_obstacles,change,continues,points):
        start = now+self.a.lead
        anchor = handoff_anchor(self.active,position,start,continues)
        velocity = (self.active.velocity_at(start) if continues and start<self.active.end
                    else (0.,0.))
        if continues and route_issue(self.rt.grid,self.active,position,now,self.a.lead,
                                     route_obstacles,self.radius,self.a.max_error):
            return
        self.number += 1
        self.last_request = now
        self.last_forecasts = dict(forecasts)
        self.last_measurements = {key:self.tracking.manager.tracks[key].stamp for key in forecasts}
        self.last_velocities = {key:tuple(self.tracking.manager.tracks[key].state[2:]) for key in forecasts}
        stop = Event()
        deadline = time.monotonic()+max(.05,self.a.lead-.10)
        obstacles = (route_obstacles if continues and not self.retry_with_all_tracks
                     else tuple(forecasts.values()))
        self.retry_with_all_tracks = False
        track_ids = tuple(sorted(key for key,obj in forecasts.items() if obj in obstacles))
        urgent = trigger in ('new_obstacle','predicted_conflict','unsafe_hold')
        lidar_radius = self.a.robot_radius+self.a.max_error

        def search():
            begin = time.perf_counter()
            prefix = None
            if (self.a.adaptive_speed and math.hypot(*velocity)>1e-6) or urgent:
                prefix = lateral_escape(
                    self.rt.grid,anchor,velocity,self.a.goal,start,self.a.horizon,
                    self.a.max_speed,self.motion_limits,obstacles,self.radius,points,lidar_radius,
                    lambda: stop.is_set() or time.monotonic()>=deadline-.035,
                    evasive=urgent,continuous=not self.a.adaptive_speed)
                if prefix is not None and urgent:
                    return prefix,dict(reason='partial_escape',expanded=0,connector_end=prefix[-1][0]),time.perf_counter()-begin
                if self.a.adaptive_speed and prefix is None and math.hypot(*velocity)>1e-6:
                    return [],dict(reason='no_safe_connector',expanded=0),time.perf_counter()-begin
            t0,x,y = prefix[-1] if prefix is not None else (start,*anchor)
            available = self.a.horizon-(t0-start)
            route,stats = [],dict(reason='budget_exhausted',expanded=0)
            if available>self.a.step:
                route,stats = rolling_route(
                    self.rt.grid,(x,y),self.a.goal,t0,self.a.step,self.a.nominal_speed,
                    available,obstacles,self.radius,stop.is_set,
                    budget_expired=lambda: time.monotonic()>=deadline-.09,
                    motion_limits=self.motion_limits,continuous=not self.a.adaptive_speed,
                    initial_velocity=velocity if prefix is None else (0.,0.),
                    speeds=(tuple(sorted({min(self.a.max_speed,v) for v in (.075,.15,.225,.30)}))
                            if self.a.adaptive_speed else (self.a.nominal_speed,)))
            if stop.is_set():
                return [],dict(reason='cancelled',expanded=stats['expanded']),time.perf_counter()-begin
            if prefix is not None:
                stats['connector_end'] = t0
                if route:
                    prefix.extend(route[1:])
                    prefix.velocities.extend(route.velocities[1:])
                    prefix.stops.extend(route.stops[1:])
                else:
                    stats['reason'] = 'partial_connector'
                route = prefix
            elif not route:
                route = lateral_escape(
                    self.rt.grid,anchor,velocity,self.a.goal,start,self.a.horizon,
                    self.a.max_speed,self.motion_limits,obstacles,self.radius,points,lidar_radius,
                    lambda: stop.is_set() or time.monotonic()>=deadline-.015,
                    continuous=not self.a.adaptive_speed)
                if route:
                    stats.update(reason='partial_escape',connector_end=route[-1][0])
            return route or [],stats,time.perf_counter()-begin

        self.search = Search(self.number,now,start,anchor,trigger,change,self.tracking.manager.stamp,
                             stop,self.worker.submit(search),track_ids=track_ids,
                             omitted_departing_track=len(obstacles)<len(forecasts),moving_handoff=continues)
        if getattr(self.a,'diagnostics',False):
            self.search.requested_forecasts = tuple((key,forecasts[key]) for key in track_ids)
            self.search.requested_position = position
            self.search.previous_plan_id = self.rt.active_plan_id
        self.log_search('requested',now)

    def save_snapshot(self,phase,stamp,position,previous_plan_id,forecast_stamp,forecasts):
        request_id,plan_id = self.search.number,self.search.plan_id
        self.rt.log.row('plan_snapshots',request_id=request_id,plan_id=plan_id,phase=phase,
                        time=stamp,robot_x=position[0],robot_y=position[1],
                        previous_plan_id=previous_plan_id,forecast_stamp=forecast_stamp,
                        obstacle_count=len(forecasts))
        self.rt.log.rows('plan_forecasts',(
            dict(request_id=request_id,plan_id=plan_id,phase=phase,track_id=track_id,
                 target_time=t,x=x,y=y,margin=obj.margin,departure_margin=obj.departure_margin)
            for track_id,obj in forecasts for t,x,y in obj.samples))

    def save_search_snapshot(self,task):
        if task.requested_position:
            self.save_snapshot('search',task.requested,task.requested_position,task.previous_plan_id,
                               task.forecast_stamp,task.requested_forecasts)

    def log_search(self,event,now,reason='',deviation=None):
        task = self.search
        result = task.stats or {}
        self.rt.log.row('replanning',time=now,request_id=task.number,event=event,
                        trigger=task.trigger,reason=reason,request_time=task.requested,
                        forecast_stamp=task.forecast_stamp,plan_start=task.start,
                        start_x=task.anchor[0],start_y=task.anchor[1],
                        track_ids=json.dumps(task.track_ids),changed_track_ids=json.dumps(task.changes['ids']),
                        forecast_shift_m=task.changes['position_change'],
                        velocity_change_m_s=task.changes['velocity_change'],
                        seconds=task.seconds,expanded=result.get('expanded'),
                        path_length=path_length(task.candidate.samples) if task.candidate else None,
                        path_deviation=deviation,plan_id=task.plan_id)

    def reject(self,now,reason,failed=False):
        if self.search.trigger in ('new_obstacle','predicted_conflict','unsafe_hold'):
            self.recovery_requested = True
        if failed:
            self.failed += 1
        else:
            self.rejected += 1
        self.log_search('failed' if failed else 'rejected',now,reason)
        self.search = None

    def collect(self,now,position,forecasts,global_issue,hold_safe,points):
        task = self.search
        if task is None:
            return
        if task.candidate is None:
            if not task.future.done():
                if now>task.start:
                    task.stop.set()
                return
            route,task.stats,task.seconds = task.future.result()
            self.rt.plan(route,task.seconds,bool(task.track_ids) and not self.a.no_prediction,
                         stats=task.stats,publish=False,request_id=task.number)
            task.plan_id = self.rt.plans
            self.save_search_snapshot(task)
            if len(route)<2:
                self.reject(now,task.stats['reason'],failed=True)
                return
            task.candidate = Trajectory(route)
            self.log_search('computed',now,task.stats['reason'])
            if now>task.start+.12:
                self.reject(now,'missed_start')
                return
        if now<task.start:
            return
        candidate = task.candidate
        if task.stop.is_set():
            self.reject(now,'cancelled')
            return
        if not matching_velocity(candidate,now,self.measured_velocity,self.motion_limits):
            self.reject(now,'handoff_velocity_mismatch')
            return
        connector_end = task.stats.get('connector_end')
        candidate_obstacles = self.route_obstacles(position,now,forecasts,route=candidate)
        for obj in candidate_obstacles:
            if (obj.departure_margin is None
                    or math.dist(position,obj.at(now))>self.radius+obj.margin):
                continue
            exit_stamp = next((t for t,x,y in candidate.samples if now<t<=obj.end
                               and math.dist((x,y),obj.at(t))>self.radius+obj.margin),
                              candidate.end)
            connector_end = max(connector_end or now,exit_stamp)
        if connector_end is not None:
            prefix = [position]+[p[1:] for p in candidate.samples if now<p[0]<=connector_end]
            if points is None or any(not clear_lidar_segment(a,b,points,
                    self.a.robot_radius+self.a.max_error+candidate.chord_error)
                    for a,b in zip(prefix,prefix[1:])):
                self.reject(now,'connector_lidar')
                return
        issue = route_issue(self.rt.grid,candidate,position,now,self.a.horizon,
                            candidate_obstacles,self.radius,min(.09,self.a.max_error))
        if issue:
            if issue=='predicted_conflict' and task.omitted_departing_track:
                self.retry_with_all_tracks = True
            self.reject(now,issue)
            return
        if now>task.start+.18 or now-self.tracking.manager.stamp>self.a.timeout:
            self.reject(now,'stale_activation')
            return
        continuation = (task.trigger=='extend_horizon' or self.active is None
                        or self.active.end-now <= max(2*self.a.lead,1.7))
        if require_cost_improvement(global_issue,continuation,task.trigger,hold_safe):
            if reverses_course(self.active,candidate,now):
                self.reject(now,'unnecessary_reversal')
                return
            old_cost = remaining_cost(self.rt.grid,self.active,now,self.a.goal,self.a.nominal_speed)
            new_cost = remaining_cost(self.rt.grid,candidate,now,self.a.goal,self.a.nominal_speed)
            if new_cost+self.a.switch_improvement>=old_cost:
                self.reject(now,'insufficient_improvement')
                return
        deviation = (max(path_error(p[1],p[2],self.active.samples) for p in candidate.samples)
                     if self.active is not None else None)
        validation = None
        if getattr(self.a,'diagnostics',False):
            validation = position,tuple((key,obj) for key,obj in forecasts.items()
                                         if obj in candidate_obstacles)
        self.install(candidate,now,deviation,validation=validation)

    def install(self,candidate,now,deviation=None,*,validation=None):
        if validation is not None:
            position,forecasts = validation
            self.save_snapshot('acceptance',now,position,self.rt.active_plan_id,
                               self.tracking.manager.stamp,forecasts)
        if self.active is not None:
            self.rt.publish_path('previous',self.active.samples)
        self.active = candidate
        self.accepted += 1
        self.recovery_requested = False
        self.evasive_until = self.search.stats.get('connector_end',-math.inf)
        self.rt.active_plan_id = self.rt.plans
        self.rt.publish_path('planned',candidate.samples)
        self.log_search('accepted',now,self.search.stats['reason'],deviation)
        self.search = None

    def recover(self,now,position,forecasts,points):
        """Use measured velocity for a bounded, fully checked immediate departure."""
        if now-self.last_escape<self.a.min_replan_interval:
            return False
        self.last_escape = now
        begin = time.monotonic()
        cap = begin+.05
        route = lateral_escape(
            self.rt.grid,position,self.measured_velocity,self.a.goal,now,self.a.horizon,
            self.a.max_speed,self.motion_limits,tuple(forecasts.values()),self.radius,points,
            self.a.robot_radius+self.a.max_error,lambda: time.monotonic()>=cap,
            continuous=not self.a.adaptive_speed)
        if (route is None or self.accepted_scan is None
                or time.monotonic()-self.accepted_scan[1]>.3):
            return False
        if self.search is not None:
            self.search.stop.set()
            self.reject(now,'replaced_by_escape')
        self.number += 1
        self.last_request = now
        stats = dict(reason='emergency_escape',expanded=0,connector_end=route[-1][0])
        task = Search(self.number,now,now,position,'unsafe_hold',self.forecast_change(now,forecasts),
                      self.tracking.manager.stamp,Event(),None,stats=stats,
                      candidate=Trajectory(route),seconds=time.monotonic()-begin,
                      track_ids=tuple(sorted(forecasts)))
        self.search = task
        self.log_search('requested',now)
        self.rt.plan(route,task.seconds,bool(forecasts) and not self.a.no_prediction,stats=stats,
                     publish=False,request_id=task.number)
        task.plan_id = self.rt.plans
        validation = None
        if getattr(self.a,'diagnostics',False):
            task.requested_forecasts = tuple(forecasts.items())
            task.requested_position = position
            task.previous_plan_id = self.rt.active_plan_id
            self.save_search_snapshot(task)
            validation = position,task.requested_forecasts
        self.install(task.candidate,now,validation=validation)
        return True

    def route_turn(self,yaw,velocity,position,now):
        """Prefer holonomic motion; turn for sustained route changes."""
        if (self.a.lidar_layout != 'front'
                or math.hypot(*velocity)<=.035
                or self.active is None
                or math.dist(position,self.a.goal)<.4):
            self.turn_heading = None
            return 0.

        target = self.active.at(min(now+3.,self.active.end))
        dx = target[0]-position[0]
        dy = target[1]-position[1]

        if math.hypot(dx,dy)<.15:
            self.turn_heading = None
            return 0.

        direction = math.atan2(dy,dx)
        velocity_heading = math.atan2(velocity[1],velocity[0])
        if abs(math.remainder(velocity_heading-direction,2*math.pi))>math.radians(55.):
            self.turn_heading = None
            return 0.
        error = math.remainder(direction-yaw,2*math.pi)

        threshold = (
            .20 if self.turn_heading is not None
            else math.radians(110.)
        )

        if abs(error)<=threshold:
            self.turn_heading = None
            return 0.

        self.turn_heading = direction
        return max(-.65,min(.65,1.8*error))

    def departure_constraints(self,position,now,forecasts,*,scan_ready):
        """Keep separation evidence until a new measurement or actual approach."""
        retained = {}
        for key,obj in forecasts.items():
            track = self.tracking.manager.tracks[key]
            if track.status(now)=='TRACKING':
                continue
            center = obj.at(now)
            offset = tuple(o-p for p,o in zip(position,center))
            distance = math.hypot(*offset)
            if distance<=self.radius:
                continue
            last_velocity = track.state[2:]
            model_velocity = obj.velocity_at(now)
            radial = sum(a*b for a,b in zip(offset,last_velocity))/distance
            relative = sum(a*(b-c) for a,b,c in zip(offset,model_velocity,self.measured_velocity))/distance
            probe = min(obj.end,now+.65)
            if radial<-.01 or relative<-.01 or math.dist(position,obj.at(probe))<distance-.005:
                continue

            saved = self.departure_clearances.get(key)
            confirmed = saved is not None and saved[0]==track.stamp
            if confirmed:
                margin = saved[1]
            elif self.active is not None and track_relevance(
                    obj,self.active,position,now,self.radius,self.measured_velocity)=='departing_clear':
                margin = obj.margin
            elif (track.confirmed and track.moving() and radial>.01
                  and distance<=self.radius+obj.margin):
                # Also permit a checked departure when the first LOST frame
                # already overlaps the grown uncertainty region.
                margin = 0.
            else:
                continue
            retained[key] = track.stamp,margin

        self.departure_clearances = retained
        if not scan_ready:
            return forecasts
        return {key:Trajectory(obj.samples,margin=obj.margin,
                               departure_margin=min(obj.margin,retained[key][1]))
                if key in retained else obj for key,obj in forecasts.items()}

    def route_obstacles(self,position,now,forecasts,route=None,*,record=False):
        route = self.active if route is None else route
        obstacles,decisions = [],{}
        for key,obj in forecasts.items():
            status = self.tracking.manager.tracks[key].status(now)
            egress = obj.departure_margin is not None
            reason = ('observed' if status=='TRACKING' else 'departing_egress' if egress else
                      track_relevance(obj,route,position,now,self.radius,getattr(self,'measured_velocity',None)))
            include = reason!='departing_clear'
            if include:
                obstacles.append(obj)
            decisions[key] = status,reason
            if record and decisions[key]!=self.obstacle_decisions.get(key):
                self.rt.log.row('obstacle_relevance',time=now,track_id=key,
                                tracking_status=status,decision='egress_only' if egress else 'retained' if include else 'excluded',
                                reason=reason,distance=math.dist(position,obj.at(now)),margin=obj.margin)
        if record:
            self.obstacle_decisions = decisions
        return tuple(obstacles)

    def step(self,s):
        now,x,y,yaw,tw = s
        position = (x,y)
        c,sine = math.cos(yaw),math.sin(yaw)
        self.measured_velocity = (c*tw.linear.x-sine*tw.linear.y,sine*tw.linear.x+c*tw.linear.y)
        self.measured_speed = math.hypot(*self.measured_velocity)
        self.diagnostics = {}
        if not self.map_ready():
            self.diagnostics['stop_reason'] = 'map_unavailable'
            self.report('SENSOR_HOLD',s)
            return
        if not self.tracking.update(now):
            self.diagnostics['stop_reason'] = self.tracking.input_issue
            self.report('SENSOR_HOLD',s)
            return
        points,scan_issue = scan_obstacles(self.rt,now,self.scan,self.buffer,self.boxes)
        if points is None and scan_issue in ('scan_stale_or_future','scan_tf_unavailable'):
            previous_scan,_ = scan_obstacles(self.rt,now,self.accepted_scan,self.buffer,self.boxes)
            if previous_scan is not None:
                points,scan_issue = previous_scan,None
        elif points is not None:
            self.accepted_scan = self.scan
        self.tracking.release_visible_tracks(now,self.scan,self.buffer)
        forecasts = self.tracking.by_id(now+self.a.horizon+self.handoff_lookahead+.7)
        forecasts = self.departure_constraints(position,now,forecasts,scan_ready=points is not None)
        obstacles = tuple(forecasts.values())
        distance = min((math.dist(position,p.at(now)) for p in obstacles),default=None)

        if self.initial is None:
            route,seconds = calculate_initial_route(self.rt.grid,self.a,position,now+self.a.startup_delay)
            if len(route)<2:
                self.rt.status = 'initial_path_failed'
                return True
            self.initial = Trajectory(route)
            self.release_at = route[0][0]
            self.rt.plan(route,seconds,False,stats={'reason':'initial_astar'},publish=False)
            self.rt.publish_path('initial',route)
        if self.started is None:
            clear = points is not None and clear_lidar_segment(
                position,position,points,self.a.robot_radius+self.a.max_error)
            if (now<self.release_at or clear is not True
                    or (self.a.execute and self.motion_pub.get_num_connections()==0)):
                self.report('PREPARING',s,distance=distance)
                return
            delta = now-self.initial.start
            self.active = Trajectory(self.initial.samples.shifted(delta))
            self.rt.active_plan_id = 1
            self.rt.publish_path('planned',self.active.samples)
            self.started = self.rt.execution_epoch = now
            self.rt.waiting = 0.
            self.rt.last_tick = now
            self.rt.length = 0.
            self.rt.log.save('execution_epoch',dict(initial_ready=self.release_at-self.a.startup_delay,
                                                   release=self.release_at,motion=now))
            if not self.a.execute:
                self.rt.status = 'plan_only'
                return True

        if (math.dist(position,self.a.goal)<.08 and self.measured_speed<=.035
                and segment_safe(position,position,now,now+self.a.horizon,obstacles,self.radius)):
            self.report('GOAL_REACHED',s,distance=distance)
            self.rt.goal_time = now
            self.rt.status = 'goal_reached'
            return True

        if not self.actor_started and (math.hypot(tw.linear.x,tw.linear.y)>.025
                                       or math.dist(position,self.a.start)>.04):
            self.motion_pub.publish(Bool(data=True))
            self.actor_started = True
            self.rt.log.save('object_motion_trigger',dict(time=now,robot_x=x,robot_y=y))

        route_obstacles = self.route_obstacles(position,now,forecasts,record=True)
        global_issue = route_issue(self.rt.grid,self.active,position,now,self.a.horizon,
                                   route_obstacles,self.radius,self.a.max_error)
        hold_safe = segment_safe(position,position,now,
                                 now+max(self.a.horizon,self.traversal_limit+2*self.a.lead),
                                 obstacles,self.radius)
        previous = self.active
        if self.search is not None and self.search.moving_handoff and now<self.search.start-.10:
            prefix = self.search.start-now
            if route_issue(self.rt.grid,self.active,position,now,prefix,route_obstacles,
                           self.radius,self.a.max_error):
                self.search.stop.set()
                if self.search.future.done():
                    self.reject(now,'unsafe_handoff_prefix')
        self.collect(now,position,forecasts,global_issue,hold_safe,points)
        if self.active is not previous:
            route_obstacles = self.route_obstacles(position,now,forecasts,record=True)
            global_issue = route_issue(self.rt.grid,self.active,position,now,self.a.horizon,
                                       route_obstacles,self.radius,self.a.max_error)
        near_issue = route_issue(self.rt.grid,self.active,position,now,max(self.traversal_limit,self.a.lead),
                                 route_obstacles,self.radius,self.a.max_error)

        desired = (0.,0.) if near_issue or self.active is None else timed_velocity(
            self.active,position,now,self.a.max_speed)
        # Fixed-speed routes already blend their holonomic velocity vectors.
        angular = (self.route_turn(yaw,desired,position,now)
                   if self.a.adaptive_speed and hold_safe and now>=self.evasive_until else 0.)
        turn_blocked = False
        if angular:
            angle = math.remainder(self.turn_heading-yaw,2*math.pi)
            turn_blocked = self.measured_speed>.035 or not hold_safe or not safe_scan_turn(
                position,now,angle,self.a.lead,obstacles,self.radius)
            if turn_blocked:
                angular = 0.
                self.turn_heading = None
            else:
                desired = (0.,0.)
        if not angular and self.previous_stamp is not None and not near_issue:
            dt = max(0.,min(.15,now-self.previous_stamp))
            desired = limit_velocity(self.previous_velocity,desired,dt,self.motion_limits)
        forward = (math.cos(yaw),math.sin(yaw))
        back = -sum(a*b for a,b in zip(forward,desired))
        if turn_blocked and back>.01:
            # A rejected turn cannot authorize a departure into the blind sector.
            desired = (0.,0.)
        else:
            backward_limit = .065
            if (not self.a.adaptive_speed and not near_issue
                    and self.active.start<=now<self.active.end):
                planned = self.active.velocity_at(now)
                backward_limit = max(backward_limit,-sum(v*axis for v,axis in zip(planned,forward)))
            if back>backward_limit:
                desired = tuple(v+(back-backward_limit)*axis for v,axis in zip(desired,forward))
        displacement = tuple(p+v*self.traversal_limit for p,v in zip(position,desired))
        clear = (None if points is None else map_segment_free(self.rt.grid,position,displacement)
                 and clear_lidar_segment(position,displacement,points,self.a.robot_radius+self.a.max_error))
        # A controller correction can differ from the route that justified
        # excluding a track. Verify the actual command, including a hold.
        motion_safe = segment_safe(position,displacement,now,now+self.traversal_limit,
                                   obstacles,self.radius)

        self.diagnostics = dict(
            global_issue=global_issue,
            near_issue=near_issue,
            motion_safe=motion_safe,
            hold_safe=hold_safe,
            clear=clear,
            obstacle_count=len(obstacles),
            route_obstacle_count=len(route_obstacles),
            stop_reason=(
                scan_issue if clear is None else
                'lidar_or_static_block' if not clear else
                'motion_conflict' if not motion_safe else
                str(near_issue) if near_issue and not angular else
                'turn_blocked' if turn_blocked else
                'none'
            )
        )
        continues = (clear is True and not angular and not near_issue and motion_safe
                     and math.hypot(*desired)>.01)
        if (points is not None and not hold_safe and not continues and
                (near_issue or not motion_safe or clear is False)):
            if self.recover(now,position,forecasts,points):
                # The connector starts at the measured velocity, so there is no
                # zero-velocity tick between the old and emergency trajectories.
                self.diagnostics.update(near_issue=None,motion_safe=True,clear=True,
                                        stop_reason='emergency_escape')
                self.report('TRACK_ROUTE',s,self.measured_velocity,distance)
                return
        change = self.forecast_change(now,forecasts)
        if not continues and (not hold_safe or turn_blocked):
            trigger = 'unsafe_hold'
        elif global_issue:
            trigger = 'new_obstacle' if change['new_object'] and global_issue=='predicted_conflict' else global_issue
        elif (math.dist(self.active.samples[-1][1:],self.a.goal)<=1e-8
              or now+self.a.lead+.65<self.evasive_until):
            trigger = None
        elif self.active.end-now<self.handoff_lookahead+self.a.lead:
            trigger = 'extend_horizon'
        elif change['ids'] and now-self.last_request>=self.a.replan_period:
            trigger = 'forecast_changed'
        elif (now-self.last_request>=2*self.a.replan_period
              and any(track.status(now)=='TRACKING' for track in self.tracking.manager.tracks.values())):
            trigger = 'better_route_check'
        else:
            trigger = None
        if (trigger and points is not None and self.search is None
                and now-self.last_request>=self.a.min_replan_interval):
            self.request(now,position,trigger,forecasts,route_obstacles,change,continues,points)

        if clear is None:
            self.report('SENSOR_HOLD',s,distance=distance)
        elif not clear:
            self.report('LIDAR_HOLD',s,distance=distance)
        elif not motion_safe or (near_issue and not angular):
            self.report('REPLAN_HOLD',s,distance=distance)
        elif angular:
            self.report('SCAN_TURN',s,distance=distance,angular=angular)
        else:
            self.report('TRACK_ROUTE' if continues else 'WAIT_SCHEDULE',s,desired,distance)

    def run(self):
        try:
            while self.rt.live():
                s = self.rt.snapshot()
                if s is None:
                    self.rt.command()
                    self.previous_velocity = (0.,0.)
                elif self.step(s):
                    return
                time.sleep(.025)
            self.rt.status = 'timeout_or_interrupted'
        finally:
            self.rt.command()
            if self.search is not None:
                self.search.stop.set()
                self.log_search('interrupted',self.rt.rospy.Time.now().to_sec(),'execution_ended')
            self.worker.shutdown(wait=True)
            self.finish_stop(self.rt.rospy.Time.now().to_sec())
            self.rt.navigation_summary = dict(
                replans=self.accepted,replan_requests=self.number,replan_failed=self.failed,
                replan_rejected=self.rejected,initial_length=path_length(self.initial.samples) if self.initial else None,
                startup_delay=self.a.startup_delay,stop_count=self.stop_count,stop_seconds=self.stop_seconds,
                detected_tracks=self.tracking.manager.next_id-1,
                lost_tracks=len({key for key,states in self.tracking.track_transitions.items() if 'LOST' in states}),
            )


def experiment(rt):
    Navigation(rt).run()


if __name__ == '__main__':
    run_main(experiment, 4)
