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


from youbot_training.real_experiment import path_error
from youbot_training.replanning import (
    departed_from_track, handoff_anchor, path_length, remaining_cost, require_cost_improvement,
    rolling_route, route_issue, safe_scan_turn, timed_velocity,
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
    route = [(t0, *start)]
    speed = a.nominal_speed

    for point in points:
        previous = route[-1]
        distance = math.hypot(
            point[0] - previous[1],
            point[1] - previous[2]
        )

        if distance < 1e-6:
            continue

        if not map_segment_free(grid, previous[1:], point):
            return [], time.perf_counter() - started

        t0 += max(a.step, distance / speed)
        route.append((t0, *point))

    return route, time.perf_counter() - started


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


def known_map_clear(rt, now, entry, buffer, s, vx, vy, boxes, horizon):
    # None означает ожидание данных. False означает измеренную блокировку.
    if rt.a.mode != 'gazebo' or entry is None:
        return None

    m, received = entry
    stamp = m.header.stamp.to_sec()

    if not (
        stamp > 0
        and -0.05 <= now - stamp <= 0.3
        and 0 <= time.monotonic() - received <= 0.3
        and m.header.frame_id == 'youbot/base_laser_'+rt.a.lidar_layout+'_link'
        and len(m.ranges) > 0
        and math.isfinite(m.angle_increment)
        and m.angle_increment > 0
        and math.isfinite(m.angle_min)
        and math.isfinite(m.range_min)
        and math.isfinite(m.range_max)
        and 0 <= m.range_min < m.range_max
    ):
        return None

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
        return None

    q = tf.rotation
    yaw = math.atan2(
        2 * (q.w*q.z + q.x*q.y),
        1 - 2 * (q.y*q.y + q.z*q.z)
    )

    ox, oy = tf.translation.x, tf.translation.y

    _, x, y, _, _ = s

    ex, ey = x + vx*horizon, y + vy*horizon

    if not map_segment_free(rt.grid, (x, y), (ex, ey)):
        return False

    dx, dy = ex-x, ey-y
    length2 = dx*dx + dy*dy
    radius = rt.a.robot_radius + rt.a.max_error

    for i, r in enumerate(m.ranges):
        if r == math.inf:
            continue

        if not math.isfinite(r) or not m.range_min <= r <= m.range_max:
            return None

        angle = yaw + m.angle_min + i*m.angle_increment
        ux, uy = math.cos(angle), math.sin(angle)
        px, py = ox+r*ux, oy+r*uy

        # Отбрасываем только ожидаемое отражение от физической поверхности.
        if any(abs(r-ray_box((ox,oy),(ux,uy),box)) <= .03 for box in boxes):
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
    omitted_rear_track: bool = False


class Navigation:
    """Owns the active schedule and exchanges immutable forecasts with one worker."""

    def __init__(self,rt):
        self.rt,self.a = rt,rt.a
        self.tracking = MultiTracking(rt)
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer)
        self.scan = self.map = None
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
        self.traversal_limit = .65
        self.previous_velocity = (0.,0.)
        self.previous_stamp = None
        self.turn_heading = None
        self.current_yaw = 0.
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

    def request(self,now,position,trigger,forecasts,route_obstacles,change,continues):
        start = now+self.a.lead
        anchor = handoff_anchor(self.active,position,start,continues)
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

        def search():
            begin = time.perf_counter()
            route,stats = rolling_route(
                self.rt.grid,anchor,self.a.goal,start,self.a.step,self.a.nominal_speed,
                self.a.horizon,obstacles,self.radius,
                lambda: stop.is_set() or time.monotonic()>=deadline,
                speeds=tuple(sorted({
                    min(self.a.max_speed, v)
                    for v in (0.075, 0.15, 0.225, 0.30)
                })),
            )
            return route,stats,time.perf_counter()-begin

        self.search = Search(self.number,now,start,anchor,trigger,change,self.tracking.manager.stamp,
                             stop,self.worker.submit(search),
                             omitted_rear_track=len(obstacles)<len(forecasts))
        self.log_search('requested',now)

    def log_search(self,event,now,reason='',deviation=None):
        task = self.search
        result = task.stats or {}
        self.rt.log.row('replanning',time=now,request_id=task.number,event=event,
                        trigger=task.trigger,reason=reason,request_time=task.requested,
                        forecast_stamp=task.forecast_stamp,plan_start=task.start,
                        start_x=task.anchor[0],start_y=task.anchor[1],
                        track_ids=json.dumps(task.changes['ids']),
                        forecast_shift_m=task.changes['position_change'],
                        velocity_change_m_s=task.changes['velocity_change'],
                        seconds=task.seconds,expanded=result.get('expanded'),
                        path_length=path_length(task.candidate.samples) if task.candidate else None,
                        path_deviation=deviation,plan_id=self.rt.plans)

    def reject(self,now,reason,failed=False):
        if failed:
            self.failed += 1
        else:
            self.rejected += 1
        self.log_search('failed' if failed else 'rejected',now,reason)
        self.search = None

    def collect(self,now,position,forecasts,global_issue,hold_safe):
        task = self.search
        if task is None:
            return
        if task.candidate is None:
            if not task.future.done():
                if now>task.start:
                    task.stop.set()
                return
            route,task.stats,task.seconds = task.future.result()
            self.rt.plan(route,task.seconds,bool(forecasts) and not self.a.no_prediction,
                         stats=task.stats,publish=False)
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
        candidate_obstacles = self.route_obstacles(
            position,self.current_yaw,now,forecasts,route=candidate)
        issue = route_issue(self.rt.grid,candidate,position,now,self.a.horizon,
                            candidate_obstacles,self.radius,min(.09,self.a.max_error))
        if issue:
            if issue=='predicted_conflict' and task.omitted_rear_track:
                self.retry_with_all_tracks = True
            self.reject(now,issue)
            return
        if now>task.start+.18 or now-self.tracking.manager.stamp>self.a.timeout:
            self.reject(now,'stale_activation')
            return
        continuation = self.active is None or self.active.end-now <= max(2*self.a.lead,1.7)
        if require_cost_improvement(global_issue,continuation,task.trigger,hold_safe):
            old_cost = remaining_cost(self.rt.grid,self.active,now,self.a.goal,self.a.nominal_speed)
            new_cost = remaining_cost(self.rt.grid,candidate,now,self.a.goal,self.a.nominal_speed)
            if new_cost+self.a.switch_improvement>=old_cost:
                self.reject(now,'insufficient_improvement')
                return
        deviation = (max(path_error(p[1],p[2],self.active.samples) for p in candidate.samples)
                     if self.active is not None else None)
        self.active = candidate
        self.accepted += 1
        self.rt.active_plan_id = self.rt.plans
        self.rt.publish_path('planned',candidate.samples)
        self.log_search('accepted',now,task.stats['reason'],deviation)
        self.search = None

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

    def route_obstacles(self,position,yaw,now,forecasts,route=None):
        route = self.active if route is None else route
        return tuple(obj for key,obj in forecasts.items()
                     if (self.a.lidar_layout != 'front'
                         or self.tracking.manager.tracks[key].status(now)=='TRACKING'
                         or not departed_from_track(obj,route,position,yaw,now,self.radius)))

    def step(self,s):
        now,x,y,yaw,tw = s
        position = (x,y)
        self.current_yaw = yaw
        self.diagnostics = {}
        if not self.map_ready() or not self.tracking.update(now):
            self.report('SENSOR_HOLD',s)
            return
        self.tracking.release_visible_tracks(now,self.scan,self.buffer)
        forecasts = self.tracking.by_id(now+self.a.horizon+self.a.lead+.7)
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
            clear = known_map_clear(self.rt,now,self.scan,self.buffer,s,0.,0.,self.boxes,self.traversal_limit)
            if (now<self.release_at or clear is not True
                    or (self.a.execute and self.motion_pub.get_num_connections()==0)):
                self.report('PREPARING',s,distance=distance)
                return
            delta = now-self.initial.start
            self.active = Trajectory([(t+delta,px,py) for t,px,py in self.initial.samples])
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

        if math.dist(position,self.a.goal)<.08 and segment_safe(position,position,now,now+.5,obstacles,self.radius):
            self.report('GOAL_REACHED',s,distance=distance)
            self.rt.goal_time = now
            self.rt.status = 'goal_reached'
            return True

        if not self.actor_started and (math.hypot(tw.linear.x,tw.linear.y)>.025
                                       or math.dist(position,self.a.start)>.04):
            self.motion_pub.publish(Bool(data=True))
            self.actor_started = True
            self.rt.log.save('object_motion_trigger',dict(time=now,robot_x=x,robot_y=y))

        route_obstacles = self.route_obstacles(position,yaw,now,forecasts)
        global_issue = route_issue(self.rt.grid,self.active,position,now,self.a.horizon,
                                   route_obstacles,self.radius,self.a.max_error)
        hold_safe = segment_safe(position,position,now,now+self.traversal_limit+2*self.a.lead,
                                 obstacles,self.radius)
        previous = self.active
        self.collect(now,position,forecasts,global_issue,hold_safe)
        if self.active is not previous:
            route_obstacles = self.route_obstacles(position,yaw,now,forecasts)
            global_issue = route_issue(self.rt.grid,self.active,position,now,self.a.horizon,
                                       route_obstacles,self.radius,self.a.max_error)
        near_issue = route_issue(self.rt.grid,self.active,position,now,max(self.traversal_limit,self.a.lead),
                                 route_obstacles,self.radius,self.a.max_error)

        desired = (0.,0.) if near_issue or self.active is None else timed_velocity(
            self.active,position,now,self.a.max_speed)
        angular = self.route_turn(yaw,desired,position,now)
        turn_blocked = False
        if angular:
            angle = math.remainder(self.turn_heading-yaw,2*math.pi)
            turn_blocked = not hold_safe or not safe_scan_turn(
                position,now,angle,self.a.lead,obstacles,self.radius)
            if turn_blocked:
                angular = 0.
                self.turn_heading = None
            else:
                desired = (0.,0.)
        if not angular and self.previous_stamp is not None and not near_issue:
            difference = tuple(a-b for a,b in zip(desired,self.previous_velocity))
            norm = math.hypot(*difference)
            limit = .8*max(0.,min(.15,now-self.previous_stamp))
            if norm>limit:
                desired = tuple(b+v*limit/norm for b,v in zip(self.previous_velocity,difference))
        forward = (math.cos(yaw),math.sin(yaw))
        back = -sum(a*b for a,b in zip(forward,desired))
        if turn_blocked and back>.01:
            # A rejected turn cannot authorize a departure into the blind sector.
            desired = (0.,0.)
        elif back>.065:
            # Limit the backward component of holonomic corrections.
            desired = tuple(v+(back-.065)*axis for v,axis in zip(desired,forward))
        displacement = tuple(p+v*self.traversal_limit for p,v in zip(position,desired))
        clear = known_map_clear(self.rt,now,self.scan,self.buffer,s,*desired,self.boxes,self.traversal_limit)
        moving = math.hypot(*desired) > .01 and not angular
        motion_obstacles = route_obstacles if moving else obstacles
        motion_safe = segment_safe(position,displacement,now,now+self.traversal_limit,
                                   motion_obstacles,self.radius)

        self.diagnostics = dict(
            global_issue=global_issue,
            near_issue=near_issue,
            motion_safe=motion_safe,
            hold_safe=hold_safe,
            clear=clear,
            obstacle_count=len(obstacles),
            route_obstacle_count=len(route_obstacles),
            stop_reason=(
                'sensor_unavailable' if clear is None else
                'lidar_or_static_block' if not clear else
                'motion_conflict' if not motion_safe else
                str(near_issue) if near_issue and not angular else
                'turn_blocked' if turn_blocked else
                'none'
            )
        )
        continues = (clear is True and not angular and not near_issue and motion_safe
                     and math.hypot(*desired)>.01)
        change = self.forecast_change(now,forecasts)
        if turn_blocked or not hold_safe:
            trigger = 'unsafe_hold'
        elif global_issue:
            trigger = 'new_obstacle' if change['new_object'] and global_issue=='predicted_conflict' else global_issue
        elif self.active.end-now<max(2*self.a.lead,1.6):
            trigger = 'extend_horizon'
        elif change['ids'] and now-self.last_request>=self.a.replan_period:
            trigger = 'forecast_changed'
        elif (now-self.last_request>=2*self.a.replan_period
              and any(track.status(now)=='TRACKING' for track in self.tracking.manager.tracks.values())):
            trigger = 'better_route_check'
        else:
            trigger = None
        if trigger and self.search is None and now-self.last_request>=self.a.min_replan_interval:
            self.request(now,position,trigger,forecasts,route_obstacles,change,continues)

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
