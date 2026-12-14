"""Адаптер реального эксперимента. Математика A* и Калмана импортируется без изменений."""
import argparse
import csv
import json
import math
import time
import datetime
from pathlib import Path

from youbot_training.planning import Grid, astar, space_time_astar, Trajectory, segment_safe
from youbot_training.prediction import KalmanCV


def arguments(kalman=False):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    p.add_argument('--base-frame', required=True)
    p.add_argument('--sensor-coverage-confirmed', action='store_true', help='Проверена видимость всей зоны разрешённого движения')
    p.add_argument('--goal', nargs=2, type=float, required=True)
    p.add_argument('--scan-topic', required=True)
    p.add_argument('--odom-topic', required=True)
    p.add_argument('--map-topic', default='/map')
    p.add_argument('--tracking-topic', default='/tracked_object/position')
    p.add_argument('--request-topic', default='/real_test/velocity_request')
    p.add_argument('--output', default='test_results')
    p.add_argument('--scenario', required=True)
    for name, default in [('max-speed', .08), ('max-angular', .15), ('robot-radius', .4),
                          ('stop-distance', .55), ('sensor-timeout', .35), ('duration', 120.),
                          ('goal-tolerance', .12), ('replan-period', 1.), ('horizon', 20.),
                          ('step', .2), ('lead', 1.), ('process-noise', .1), ('measurement-noise', .0025), ('object-radius', .3), ('max-error', .12)]:
        p.add_argument('--'+name, type=float, default=default)
    a = p.parse_args()
    for k, v in vars(a).items():
        if isinstance(v, float) and (not math.isfinite(v) or v <= 0): p.error(k+' must be finite and positive')
    if not all(math.isfinite(v) for v in a.goal): p.error('finite goal required')
    if a.execute and not a.sensor_coverage_confirmed: p.error('--execute requires --sensor-coverage-confirmed')
    a.kalman = kalman
    return a


class Log:
    def __init__(self, a):
        self.root = Path(a.output) / (("astar_kalman_" if a.kalman else "astar_")+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.root.mkdir(parents=True)
        self.files = {}
        self.meta = dict(vars(a), algorithm='astar_kalman' if a.kalman else 'astar',
                         experiment_id=self.root.name, date=datetime.datetime.now().astimezone().isoformat(),
                         synthetic=False, state='initializing', limitations=['Single known-size ROI object; no persistent object identity', 'Map and odometry must share fixed frame', 'Distances are sensor ranges or estimated object-centre distances'])
        self.save('metadata', self.meta)
        schemas = {'data': 'time elapsed x y yaw vx vy wz cmd_vx cmd_vy cmd_wz distance_to_goal lidar_distance dynamic_distance path_error plan_id status dynamic_count kalman_updates route_changes emergency_stops',
                   'path': 'plan_id time target_time x y',
                   'obstacles': 'time track_id measured_x measured_y estimated_x estimated_y vx vy',
                   'planning': 'time plan_id seconds length prediction_seconds prediction_used success',
                   'scan_obstacles': 'time x y',
                   'events': 'time elapsed reason',
                   'lidar': 'time frame angle_min angle_increment range_min range_max ranges'}
        if a.kalman: schemas['predictions'] = 'time target_time track_id x y'
        for name, fields in schemas.items():
            f = (self.root/(name+'.csv')).open('w', newline='')
            w = csv.DictWriter(f, fieldnames=fields.split()); w.writeheader(); f.flush()
            self.files[name] = f, w
    def save(self, name, value):
        (self.root/(name+'.json')).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    def row(self, name, **values):
        if name not in self.files:
            f = (self.root/(name+'.csv')).open('w', newline='')
            w = csv.DictWriter(f, fieldnames=list(values)); w.writeheader()
            self.files[name] = f, w
        f, w = self.files[name]; w.writerow(values); f.flush()
    def close(self):
        for f, _ in self.files.values(): f.close()


def path_error(x, y, route):
    errors = []
    for a, b in zip(route, route[1:]):
        dx, dy = b[1]-a[1], b[2]-a[2]
        u = max(0., min(1., ((x-a[1])*dx+(y-a[2])*dy)/(dx*dx+dy*dy))) if dx*dx+dy*dy else 0.
        errors.append(math.hypot(x-a[1]-u*dx, y-a[2]-u*dy))
    return min(errors) if errors else None


def run(kalman=False):
    a = arguments(kalman)
    import rospy
    import tf
    import tf2_ros
    import tf2_geometry_msgs
    from nav_msgs.msg import Odometry, OccupancyGrid
    from sensor_msgs.msg import LaserScan
    from geometry_msgs.msg import PointStamped, TwistStamped
    rospy.init_node('real_astar_kalman_test' if kalman else 'real_astar_test')
    if rospy.get_param('/use_sim_time', False): raise RuntimeError('Real experiment requires wall ROS time')
    log = Log(a)
    state = {}; filt = KalmanCV(a.process_noise, a.measurement_noise); last_measurement = None; estimate = None; updates = 0
    buffer = tf2_ros.Buffer(); listener = tf2_ros.TransformListener(buffer)
    def store(key, msg): state[key] = (msg, time.monotonic())
    subscribers = [rospy.Subscriber(a.scan_topic, LaserScan, lambda m: store('scan', m), queue_size=1),
                   rospy.Subscriber(a.odom_topic, Odometry, lambda m: store('odom', m), queue_size=1),
                   rospy.Subscriber(a.map_topic, OccupancyGrid, lambda m: store('map', m), queue_size=1)]
    if kalman: subscribers.append(rospy.Subscriber(a.tracking_topic, PointStamped, lambda m: store('track', m), queue_size=1))
    # В dry-run не создаётся ни одного издателя команд, включая нулевые команды.
    pub = rospy.Publisher(a.request_topic, TwistStamped, queue_size=1) if a.execute else None
    def command(vx=0., vy=0., wz=0.):
        if pub:
            m = TwistStamped(); m.header.stamp = rospy.Time.now(); m.header.frame_id = a.base_frame
            m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = vx, vy, wz; pub.publish(m)
    started = time.monotonic(); route = []; full_route = []; plans = 0; changes = 0; emergencies = 0
    status = 'waiting_for_input'; last_plan = -math.inf; last_scan = None; previous = None; length = 0.; min_range = None
    try:
        while not rospy.is_shutdown() and time.monotonic()-started < a.duration:
            command()  # Во время вычисления маршрута watchdog получает только остановку.
            now = rospy.Time.now().to_sec(); elapsed = time.monotonic()-started
            snap = dict(state)
            required = ['scan', 'odom', 'map'] + (['track'] if kalman else [])
            if not all(k in snap for k in required):
                rospy.logwarn_throttle(2., 'Missing topics: '+str([k for k in required if k not in snap])); time.sleep(.05); continue
            for key in ['scan', 'odom'] + (['track'] if kalman else []):
                msg, received = snap[key]
                if not (0 < msg.header.stamp.to_sec() <= now and now-msg.header.stamp.to_sec() <= a.sensor_timeout and time.monotonic()-received <= a.sensor_timeout):
                    raise RuntimeError('stale_or_invalid_'+key)
            scan = snap['scan'][0]; odom = snap['odom'][0]; m = snap['map'][0]
            frame = m.header.frame_id
            if 'map_saved' not in state:
                log.save('map', dict(frame=frame, width=m.info.width,height=m.info.height,resolution=m.info.resolution,data=list(m.data),origin=dict(x=m.info.origin.position.x,y=m.info.origin.position.y,q=[m.info.origin.orientation.x,m.info.origin.orientation.y,m.info.origin.orientation.z,m.info.origin.orientation.w])))
                state['map_saved'] = True
            if not frame or odom.header.frame_id != frame: raise RuntimeError('map_odom_frame_mismatch')
            if odom.child_frame_id != a.base_frame: raise RuntimeError('odom_child_frame_mismatch')
            pos = odom.pose.pose.position; q = odom.pose.pose.orientation
            if not all(math.isfinite(v) for v in (pos.x,pos.y,q.x,q.y,q.z,q.w)) or abs(sum(v*v for v in (q.x,q.y,q.z,q.w))-1)> .01: raise RuntimeError('invalid_odometry')
            if previous: length += math.hypot(pos.x-previous[0],pos.y-previous[1])
            previous = pos.x,pos.y
            yaw = tf.transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])[2]
            transform = buffer.lookup_transform(frame, scan.header.frame_id, scan.header.stamp, rospy.Duration(.1))
            points = []
            valid = [r for r in scan.ranges if math.isfinite(r) and scan.range_min <= r <= scan.range_max]
            if not valid: raise RuntimeError('no_valid_lidar_returns')
            nearest = min(valid); min_range = nearest if min_range is None else min(min_range, nearest)
            if scan.header.stamp.to_sec() != last_scan:
                last_scan = scan.header.stamp.to_sec()
                # Полный скан: inf/NaN сохраняются отдельными текстовыми значениями, не нулями.
                log.row('lidar', time=last_scan, frame=scan.header.frame_id, angle_min=scan.angle_min, angle_increment=scan.angle_increment, range_min=scan.range_min, range_max=scan.range_max, ranges=json.dumps([r if math.isfinite(r) else str(r) for r in scan.ranges]))
            for i, r in enumerate(scan.ranges):
                if not math.isfinite(r) or not scan.range_min <= r <= scan.range_max: continue
                p = PointStamped(); p.header = scan.header; angle = scan.angle_min+i*scan.angle_increment
                p.point.x, p.point.y = r*math.cos(angle), r*math.sin(angle)
                pt = tf2_geometry_msgs.do_transform_point(p, transform).point; points.append((pt.x,pt.y))
            prediction_started = time.perf_counter(); trajectories = []; dynamic_distance = None
            if kalman:
                track = snap['track'][0]; stamp = track.header.stamp.to_sec()
                if track.header.frame_id != frame: raise RuntimeError('tracking_frame_mismatch')
                if stamp != last_measurement:
                    if last_measurement is not None and stamp <= last_measurement: raise RuntimeError('tracking_clock_reversed')
                    estimate = filt.update([track.point.x,track.point.y], None if last_measurement is None else stamp-last_measurement)
                    last_measurement = stamp; updates += 1
                    log.row('obstacles', time=stamp, track_id='roi_object', measured_x=track.point.x, measured_y=track.point.y, estimated_x=estimate[0], estimated_y=estimate[1], vx=estimate[2], vy=estimate[3])
                    for i in range(int((a.horizon+a.lead+1)/a.step)+2):
                        dt = i*a.step
                        log.row('predictions', time=stamp, target_time=stamp+dt, track_id='roi_object', x=estimate[0]+estimate[2]*dt, y=estimate[1]+estimate[3]*dt)
                samples = [(stamp+i*a.step, estimate[0]+estimate[2]*i*a.step, estimate[1]+estimate[3]*i*a.step) for i in range(int((a.horizon+a.lead+1)/a.step)+2)]
                trajectories = [Trajectory(samples)]
                dynamic_distance = math.hypot(pos.x-track.point.x,pos.y-track.point.y)
            prediction_time = time.perf_counter()-prediction_started
            if nearest < a.stop_distance:
                emergencies += 1; status = 'lidar_emergency_stop'; break
            distance = math.hypot(a.goal[0]-pos.x,a.goal[1]-pos.y)
            if distance <= a.goal_tolerance: status = 'goal_reached'; break
            if elapsed-last_plan >= a.replan_period+(a.lead if kalman else 0.) or not route:
                planning_started = time.perf_counter()
                oq = m.info.origin.orientation
                roll,pitch,angle = tf.transformations.euler_from_quaternion([oq.x,oq.y,oq.z,oq.w])
                if abs(roll)+abs(pitch)>1e-6: raise RuntimeError('nonplanar_map')
                data = list(m.data)
                base = Grid(m.info.width,m.info.height,m.info.resolution,data,(m.info.origin.position.x,m.info.origin.position.y),angle,0.)
                for x,y in points:
                    cell = base.cell(x,y)
                    if 0<=cell[0]<base.width and 0<=cell[1]<base.height: data[cell[1]*base.width+cell[0]]=100
                    log.row('scan_obstacles', time=scan.header.stamp.to_sec(), x=x,y=y)
                grid = Grid(base.width,base.height,base.res,data,base.origin,angle,a.robot_radius+a.max_error)
                start, goal = grid.cell(pos.x,pos.y), grid.cell(*a.goal)
                t0 = now+a.lead
                if kalman:
                    cells = space_time_astar(grid,start,goal,trajectories,t0,a.step,a.max_speed*.7,a.horizon,a.robot_radius+a.object_radius+a.max_error,max_expansions=30000)
                    new = [(t0+k*a.step,*grid.world((x,y))) for x,y,k in cells]
                else:
                    cells = astar(grid,start,goal,max_expansions=30000)
                    new = [(0.,*grid.world(c)) for c in cells]
                duration = time.perf_counter()-planning_started
                plans += 1; changes += bool(route and [(r[1],r[2]) for r in route] != [(r[1],r[2]) for r in new])
                route = new; full_route = list(new); last_plan = elapsed
                plen = sum(math.hypot(b[1]-aa[1],b[2]-aa[2]) for aa,b in zip(route,route[1:]))
                log.row('planning', time=now, plan_id=plans, seconds=duration, length=plen, prediction_seconds=prediction_time, prediction_used=kalman, success=bool(route))
                for t,x,y in route: log.row('path', plan_id=plans, time=now, target_time=t if kalman else None,x=x,y=y)
                log.meta.update(frame=frame,map_resolution=m.info.resolution); log.save('metadata',log.meta)
                # Планирование может занять долгое время: команда разрешена только на следующей итерации.
                continue
            vx = vy = 0.; err = path_error(pos.x,pos.y,full_route)
            if route:
                if kalman:
                    tr = Trajectory(route) if len(route)>1 else None
                    if tr and tr.start <= now < tr.end:
                        target = tr.at(now); future = min(now+.1,tr.end); look = tr.at(future)
                        if math.hypot(target[0]-pos.x,target[1]-pos.y)>a.max_error: raise RuntimeError('timed_tracking_error')
                        if not segment_safe((pos.x,pos.y),look,now,future,trajectories,a.robot_radius+a.object_radius+a.max_error): raise RuntimeError('prediction_emergency_stop')
                        vx = (look[0]-target[0])/(future-now)+2*(target[0]-pos.x)
                        vy = (look[1]-target[1])/(future-now)+2*(target[1]-pos.y)
                else:
                    while len(route)>1 and math.hypot(route[0][1]-pos.x,route[0][2]-pos.y)<.06: route.pop(0)
                    vx,vy = .6*(route[0][1]-pos.x),.6*(route[0][2]-pos.y)
            speed = math.hypot(vx,vy)
            if speed>a.max_speed: vx*=a.max_speed/speed; vy*=a.max_speed/speed
            bx,by = math.cos(yaw)*vx+math.sin(yaw)*vy,-math.sin(yaw)*vx+math.cos(yaw)*vy
            # Проверка возраста повторяется после вычислений до выдачи команды.
            if any(rospy.Time.now().to_sec()-snap[k][0].header.stamp.to_sec()>a.sensor_timeout for k in ['scan','odom']+(['track'] if kalman else [])): raise RuntimeError('input_expired_during_computation')
            if pub and pub.get_num_connections() == 0: raise RuntimeError('watchdog_not_connected')
            command(bx,by)
            tw = odom.twist.twist
            status = 'executing' if a.execute else 'dry_run'
            log.row('data', time=now, elapsed=elapsed,x=pos.x,y=pos.y,yaw=yaw,vx=tw.linear.x,vy=tw.linear.y,wz=tw.angular.z,cmd_vx=bx if a.execute else None,cmd_vy=by if a.execute else None,cmd_wz=0. if a.execute else None,distance_to_goal=distance,lidar_distance=nearest,dynamic_distance=dynamic_distance,path_error=err,plan_id=plans,status=status,dynamic_count=1 if kalman else None,kalman_updates=updates if kalman else None,route_changes=changes,emergency_stops=emergencies)
            rospy.loginfo_throttle(2., '%s: goal %.3f m, lidar %.3f m, plans %d',status,distance,nearest,plans)
            time.sleep(.05)
        if status not in ('goal_reached','lidar_emergency_stop'): status = 'interrupted' if rospy.is_shutdown() else 'timeout'
    except KeyboardInterrupt: status = 'interrupted'
    except Exception as exc:
        status = 'error: '+str(exc); emergencies += int(a.execute); rospy.logerr(status)
    finally:
        command()
        log.row('events',time=rospy.Time.now().to_sec(),elapsed=time.monotonic()-started,reason=status)
        log.meta['state']=status; log.save('metadata',log.meta)
        log.save('summary',dict(state=status,success=status=='goal_reached',duration=time.monotonic()-started,actual_length=length,planning_count=plans,replans=max(0,plans-1),route_changes=changes,kalman_updates=updates,emergency_stops=emergencies,min_obstacle_distance=min_range))
        log.close(); print(str(log.root))
