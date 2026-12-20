#!/usr/bin/env python3
"""Shared I/O and safety adapters; experiment loops live in separate scripts."""
import argparse
from bisect import bisect_left
from collections import deque
import csv
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import socket
import sys
import time

from geometry_msgs.msg import TwistStamped

# Also supports direct python3 scripts/experiment_N.py after sourcing ROS.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from youbot_training.planning import Grid, Trajectory
from youbot_training.prediction import (
    KalmanCV, POTENTIAL_DEFAULTS, PotentialForcePredictor, StaticObstacles,
    preferred_velocity,
)
from youbot_training.real_experiment import path_error
from youbot_training.scenes import SCENES, read_scene, rectangles, scene_motions


SCENARIOS = ('original', 'stationary', 'uniform', 'speed_change', 'variable_speed', 'turn', 'near_wall', 'occlusion')
EVALUATION_HORIZONS = (0., .5, 1., 2., 3.)


def arguments(number):
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['gazebo', 'real'], default='real')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--force-scale', type=float, default=.6)
    if number == 2:
        p.add_argument('--stationary-robot', action='store_true')
        p.add_argument('--observation-duration', type=float, default=30.)
    p.add_argument('--execute', action='store_true')
    for flag in ['zone-confirmed', 'estop-confirmed', 'driver-timeout-confirmed', 'sensor-confirmed']:
        p.add_argument('--'+flag, action='store_true')
    p.add_argument('--without-person', action='store_true')
    p.add_argument('--no-prediction', action='store_true',
                   help='Use a stationary estimate; overrides --prediction-method')
    p.add_argument('--prediction-method', choices=('kalman', 'potential'), default='kalman')
    p.add_argument('--preferred-velocity', choices=('current', 'mean'), default='mean')
    p.add_argument('--process-noise', type=float, default=.1)
    p.add_argument('--max-measurement-gap', type=float, default=1.)
    p.add_argument('--motion-scenario', choices=SCENARIOS, default='original')
    p.add_argument('--scene', choices=SCENES, default='original')
    p.add_argument('--scene-file')
    p.add_argument('--lidar-layout', choices=('front','surround'), default='front')
    p.add_argument('--measurement-source', choices=('synthetic', 'lidar', 'external'))
    for key, default in POTENTIAL_DEFAULTS.items():
        p.add_argument('--'+key.replace('_', '-'), type=float, default=default)
    p.add_argument('--goal', nargs=2, type=float, default=[4.2, 0.])
    p.add_argument('--start', nargs=2, type=float, default=[.2, 0.])
    p.add_argument('--obstacle', nargs=4, type=float, default=[2., 0., .8, 1.6], metavar=('X','Y','SX','SY'))
    p.add_argument('--bounds', nargs=4, type=float, default=[-1., -3., 6., 3.])
    p.add_argument('--resolution', type=float, default=.2)
    p.add_argument('--robot-radius', type=float, default=.4)
    p.add_argument('--max-error', type=float, default=.15)
    p.add_argument('--max-speed', type=float, default=.2)
    p.add_argument('--duration', type=float, default=120.)
    p.add_argument('--timeout', type=float, default=.5)
    p.add_argument('--step', type=float, default=.25)
    p.add_argument('--horizon', type=float, default=50.)
    p.add_argument('--replan-period', type=float, default=2.)
    p.add_argument('--lead', type=float, default=.7)
    if number == 4:
        p.add_argument('--startup-delay', type=float, default=10.)
        p.add_argument('--nominal-speed', type=float, default=.15)
        p.add_argument('--adaptive-speed', action='store_true')
        p.add_argument('--robot-acceleration', type=float, default=.8)
        p.add_argument('--robot-braking', type=float, default=.8)
        p.add_argument('--object-profiles', default='{}',
                       help='JSON map of configured object names to motion overrides')
        p.add_argument('--min-replan-interval', type=float, default=.45)
        p.add_argument('--forecast-change', type=float, default=.18)
        p.add_argument('--velocity-change', type=float, default=.055)
        p.add_argument('--switch-improvement', type=float, default=.22)
    p.add_argument('--noise-std', type=float, default=.05)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--object-speed', type=float, default=.12)
    p.add_argument('--object-x', type=float, default=2.)
    p.add_argument('--object-y', type=float, default=-2.)
    p.add_argument('--odom-topic')
    p.add_argument('--cmd-topic')
    p.add_argument('--frame')
    p.add_argument('--base-frame')
    p.add_argument('--tracking-topic', default='/experiment/measurement')
    p.add_argument('--safety-topic', default='/experiment/safety_clear')
    p.add_argument('--output')

    import rospy

    a = p.parse_args(rospy.myargv()[1:])
    if not math.isfinite(a.force_scale) or a.force_scale <= 0.:
        p.error('--force-scale must be finite and positive')
    if number == 2 and (not math.isfinite(a.observation_duration) or a.observation_duration <= 0.):
        p.error('--observation-duration must be finite and positive')
    a.number = number
    if a.scene != 'original' and (number != 4 or a.mode != 'gazebo' or not a.scene_file):
        p.error('configured scenes require Gazebo experiment 4 and --scene-file')
    if a.scene_file:
        try:
            a.scene_config = read_scene(a.scene_file,a.scene,json.loads(getattr(a,"object_profiles","{}")))
        except (OSError, KeyError, TypeError, ValueError) as error:
            p.error(f'invalid scene configuration {error}')
    else:
        a.scene_config = {}
    for key, value in vars(a).items():
        if not isinstance(value, float) or key in ('object_x', 'object_y'):
            continue
        nonnegative = key in ('process_noise', 'repulsive_gain', 'startup_delay')
        if not math.isfinite(value) or value < 0 or (value == 0 and not nonnegative):
            p.error(key+' must be finite and '+('nonnegative' if nonnegative else 'positive'))
    a.measurement_source = a.measurement_source or ('synthetic' if a.mode == 'gazebo' else 'external')
    if a.output is None:
        a.output = ('experiment_results_potential' if a.prediction_method == 'potential'
                    or a.motion_scenario != 'original' else 'experiment_results')
    if not all(math.isfinite(x) for x in a.start+a.goal+a.bounds+a.obstacle+[a.object_x,a.object_y]):
        p.error('nonfinite geometry')
    if a.bounds[0]>=a.bounds[2] or a.bounds[1]>=a.bounds[3] or min(a.obstacle[2:])<=0:
        p.error('invalid bounds/obstacle')
    if number == 4:
        if a.mode != 'gazebo':
            p.error('Experiment 4 is Gazebo only')
        if a.nominal_speed > a.max_speed or a.horizon <= 2*a.lead+a.step:
            p.error('nominal speed must fit the limit and the horizon must cover plan activation')
    sim = a.mode == 'gazebo'
    a.odom_topic = a.odom_topic or ('/youbot/odom' if sim else '/youbot_base/mecanum_drive_controller/odom')
    a.cmd_topic = a.cmd_topic or ('/youbot/cmd_vel' if sim else '/youbot_base/mecanum_drive_controller/cmd_vel')
    a.frame = a.frame or ('youbot/odom' if sim else 'odom')
    a.base_frame = a.base_frame or ('youbot/base_link' if sim else 'base_link')
    if a.execute and not sim:
        if not (a.zone_confirmed and a.estop_confirmed and a.driver_timeout_confirmed):
            p.error('real execution requires --zone-confirmed --estop-confirmed --driver-timeout-confirmed and live safety heartbeat')
        if a.max_speed > .08: p.error('real speed limit is 0.08 m/s')
        if number in (2,3) and not (number==2 and a.without_person) and not a.sensor_confirmed:
            p.error('human trial requires reliable independent obstacle detection: --sensor-confirmed')
    return a


def static_box(a):
    '''Возвращает исходный прямоугольник сцены, включая опциональные сценарии.'''
    if a.number in (1, 4) or getattr(a, 'motion_scenario', 'original') in ('near_wall', 'occlusion'):
        return a.obstacle
    return None


def static_boxes(a):
    """Возвращает физические блоки настроенной или исходной сцены."""
    if getattr(a,'scene','original') != 'original':
        return a.scene_config['boxes']
    box = static_box(a)
    return [box] if box is not None else []


def physical_geometry(a):
    """Создаёт границы для предиктора без запаса робота."""
    boxes = rectangles(static_boxes(a))
    return StaticObstacles([[box] for box in boxes]) if boxes else None


def potential_parameters(a):
    '''Собирает параметры одной модели для Runtime, Tracking и replay.'''
    return {name: getattr(a, name, default) for name, default in POTENTIAL_DEFAULTS.items()}


def selected_method(a):
    '''Фиксирует приоритет стационарного режима.'''
    return 'stationary' if getattr(a, 'no_prediction', False) else getattr(a, 'prediction_method', 'kalman')


def make_grid(a):
    xmin,ymin,xmax,ymax = a.bounds
    w,h = int(round((xmax-xmin)/a.resolution)),int(round((ymax-ymin)/a.resolution))
    boxes = static_boxes(a)
    half = a.resolution/2
    data = [100 if any(abs(xmin+(i+.5)*a.resolution-bx)<=sx/2+half
                       and abs(ymin+(j+.5)*a.resolution-by)<=sy/2+half
                       for bx,by,sx,sy in boxes) else 0
            for j in range(h) for i in range(w)]
    return Grid(w,h,a.resolution,data,(xmin,ymin),robot_radius=a.robot_radius+a.max_error), data


def write_kalman_diagnostics(log, stamp, track_id, record):
    log.row('kalman_diagnostics',time=stamp,track_id=track_id,
            **{name:json.dumps(value) for name,value in record.items()})


def force_rows(stamp, track_id, samples):
    for sample in samples:
        yield dict(forecast_time=stamp,track_id=track_id,
                   target_time=sample['target_time'],x=sample['x'],y=sample['y'],
                   **{key:json.dumps(sample[key]) for key in
                      ('recovery','repulsion','total_before','total_after')})


class Results:
    def __init__(self,a):
        self.root=Path(a.output)/('experiment_%d_'%a.number+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.root.mkdir(parents=True)
        self.files={}
        boxes = static_boxes(a)
        motions = scene_motions(a.scene_config, a.seed) if getattr(a, 'scene', 'original') != 'original' else []
        self.save('metadata', dict(vars(a), static_obstacle_count=len(boxes),
                                  dynamic_obstacle_count=len(motions) if motions else int(a.number != 1 and not a.without_person),
                                  static_boxes=boxes, motion_models=[vars(motion) for motion in motions],
                                  synthetic_measurements=a.measurement_source == 'synthetic',
                                  effective_prediction_method=selected_method(a),
                                  potential_parameters=potential_parameters(a),
                                  preferred_velocity_samples=5,
                                  filter_parameters=dict(process_noise=a.process_noise,
                                                         measurement_noise=a.noise_std**2,
                                                         max_measurement_gap=a.max_measurement_gap),
                                  map_source='predefined_known_map', ground_truth_source='gazebo' if a.mode=='gazebo' else None))
    def save(self,name,value):
        (self.root/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    def row(self,name,**values):
        self.rows(name,(values,))

    def rows(self,name,values):
        values = iter(values)
        first = next(values,None)
        if first is None:
            return
        if name not in self.files:
            f=(self.root/(name+'.csv')).open('w',newline='')
            w=csv.DictWriter(f,fieldnames=list(first)); w.writeheader(); self.files[name]=(f,w)
        f,w=self.files[name]; w.writerow(first); w.writerows(values); f.flush()
    def close(self):
        for f,w in self.files.values(): f.close()


class Runtime:
    def __init__(self,a):
        import rospy
        from nav_msgs.msg import Odometry, Path as RosPath
        from geometry_msgs.msg import PointStamped, TwistStamped
        self.grid,data=make_grid(a)
        self.a=a; self.rospy=rospy; self.log=Results(a); self.state={}; self.guard=None
        self.started=time.monotonic(); self.epoch=None; self.previous=None; self.length=0.; self.waiting=0.; self.minimum=None; self.plans=0; self.status='initializing'; self.last_tick=None
        if bool(rospy.get_param('/use_sim_time',False)) != (a.mode=='gazebo'):
            raise RuntimeError('ROS time mode does not match --mode')
        if a.mode=='gazebo' and os.environ.get('ROS_MASTER_URI','http://localhost:11311').split('//')[-1].split(':')[0] not in ('localhost','127.0.0.1',socket.gethostname(),socket.getfqdn()):
            raise RuntimeError('Gazebo experiments require a local ROS master')
        def store(key,msg): self.state[key]=(msg,time.monotonic())
        self.subs=[rospy.Subscriber(a.odom_topic,Odometry,lambda m:store('odom',m),queue_size=1),
                   rospy.Subscriber(a.tracking_topic,PointStamped,lambda m:store('measurement',m),queue_size=100),
                   rospy.Subscriber('/experiment/truth',PointStamped,lambda m:store('truth',m),queue_size=100)]
        self.paths={name:rospy.Publisher('/experiment/'+name,RosPath,queue_size=1,latch=True) for name in ('planned','actual','prediction','initial','previous')}
        self.odom_fault_since = None
        self.audit = None
        self.track_display = None
        if a.mode == 'gazebo' and a.number == 4:
            from experiment_audit import GazeboAudit
            from experiment_display import ExperimentDisplay
            self.track_display = ExperimentDisplay(self)
            self.audit = GazeboAudit(rospy,a,self.log,static_boxes(a))
            self.subs.extend(self.audit.subs)
        self.actual=[]; self.truth_stamp=None; self.minimum_truth=None; self.tracking_updates=0
        self.request='/experiment/velocity_request'
        self.pub=rospy.Publisher(self.request,TwistStamped,queue_size=1) if a.execute else None
        
        if a.execute:
            command = [
                sys.executable,
                str(Path(__file__).with_name('experiment_watchdog.py')),
                '--execute',
                '--mode', a.mode,
                '--odom-topic', a.odom_topic,
                '--cmd-topic', a.cmd_topic,
                '--frame', a.frame,
                '--base-frame', a.base_frame,
                '--request-topic', self.request,
                '--safety-topic', a.safety_topic,
                '--timeout', str(a.timeout),
                '--max-speed', str(a.max_speed),
                '--bounds', *[str(v) for v in a.bounds],
                '--margin', str(a.robot_radius + a.max_error)
            ]

            if a.mode == 'real':
                command.append('--real-safety-confirmed')
            elif a.number == 4:
                command.extend(['--max-rotation-speed','0.65'])

            self.guard = subprocess.Popen(command)

        self.log.save('map',dict(bounds=a.bounds,resolution=a.resolution,width=self.grid.width,height=self.grid.height,data=data,obstacle=static_box(a),static_boxes=static_boxes(a),frame=a.frame))
    def snapshot(self):
        r=self.rospy
        if self.guard is not None and self.guard.poll() is not None: raise RuntimeError('watchdog exited')
        if 'odom' not in self.state:
            startup_limit = 25. if self.a.mode == 'gazebo' else 10.
            if time.monotonic()-self.started > startup_limit:
                raise RuntimeError('no odometry')
            time.sleep(.05); return None
        od, received = self.state['odom']

        # Read current time after obtaining odometry
        now = r.Time.now().to_sec()

        stamp = od.header.stamp.to_sec()
        ros_age = now - stamp
        wall_age = time.monotonic() - received

        future_tolerance = (
            0.05 if self.a.mode == 'gazebo' else 0.02
        )

        reason = None

        if stamp <= 0:
            reason = 'invalid timestamp'
        elif ros_age < -future_tolerance:
            reason = 'future timestamp'
        elif ros_age > self.a.timeout:
            reason = 'ROS time timeout'
        elif wall_age > self.a.timeout:
            reason = 'wall time timeout'

        if reason in ('future timestamp','ROS time timeout','wall time timeout') and self.a.mode == 'gazebo':
            # /clock и /odom доставляются независимо. Не продвигаем симвремя по одометрии.
            received_at = time.monotonic()
            if self.odom_fault_since is None:
                self.odom_fault_since = received_at
            self.command()
            if received_at-self.odom_fault_since <= max(2.,self.a.timeout):
                r.logwarn_throttle(2., 'Holding zero command until odometry is usable: %s', reason)
                time.sleep(.025)
                return None
        else:
            self.odom_fault_since = None

        if reason is not None:
            r.logerr(
                '[ODOM ERROR] reason=%s now=%.6f '
                'stamp=%.6f ros_age=%.6f '
                'wall_age=%.6f timeout=%.3f',
                reason, now, stamp,
                ros_age, wall_age, self.a.timeout
            )
            raise RuntimeError('stale odometry: ' + reason)

        if od.header.frame_id.lstrip('/')!=self.a.frame or od.child_frame_id.lstrip('/')!=self.a.base_frame: raise RuntimeError('odometry frame mismatch')
        q=od.pose.pose.orientation; p=od.pose.pose.position
        values=[p.x,p.y,q.x,q.y,q.z,q.w,od.twist.twist.linear.x,od.twist.twist.linear.y,od.twist.twist.angular.z]
        if not all(math.isfinite(v) for v in values) or abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)>.01: raise RuntimeError('invalid odometry')
        import tf
        roll,pitch,yaw=tf.transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])
        if abs(roll)+abs(pitch)>.1: raise RuntimeError('nonplanar odometry')
        if not self.grid.free(self.grid.cell(p.x,p.y)): raise RuntimeError('robot outside free known map')
        if self.epoch is None:
            if math.hypot(p.x-self.a.start[0],p.y-self.a.start[1])>.3: raise RuntimeError('robot not at configured start')
            self.epoch=now
        if self.previous is not None: self.length+=math.hypot(p.x-self.previous[0],p.y-self.previous[1])
        self.previous=(p.x,p.y)
        truth=self.state.get('truth')
        if truth is not None and truth[0].header.stamp.to_sec()!=self.truth_stamp:
            m=truth[0]; self.truth_stamp=m.header.stamp.to_sec()
            if m.header.frame_id!=self.a.frame: raise RuntimeError('truth frame mismatch')
            self.log.row('truth',time=self.truth_stamp,x=m.point.x,y=m.point.y)
        self.actual.append((now,p.x,p.y))
        if len(self.actual)%5==0: self.publish_path('actual',self.actual)
        return now,p.x,p.y,yaw,od.twist.twist
    def live(self):
        return not self.rospy.is_shutdown() and time.monotonic()-self.started<self.a.duration

    def command(self, vx=0., vy=0., yaw=0., *, angular=0.):
        speed = math.hypot(vx, vy)
        scale = min(1., self.a.max_speed/speed) if speed else 1.

        bx = (math.cos(yaw)*vx + math.sin(yaw)*vy)*scale
        by = (-math.sin(yaw)*vx + math.cos(yaw)*vy)*scale

        self.angular_request = angular if self.pub else 0.
        if self.pub:
            m=TwistStamped(); m.header.stamp=self.rospy.Time.now(); m.header.frame_id=self.a.base_frame
            m.twist.linear.x,m.twist.linear.y=bx,by
            m.twist.angular.z=angular
            self.pub.publish(m)
        return (bx,by) if self.pub else (0.,0.)

    def publish_path(self,name,route):
        from nav_msgs.msg import Path as RosPath
        from geometry_msgs.msg import PoseStamped
        msg=RosPath(); msg.header.frame_id=self.a.frame; msg.header.stamp=self.rospy.Time.now()
        if name == 'prediction' and route:
            msg.header.stamp = self.rospy.Time.from_sec(route[0][0])
        for t,x,y in route:
            pose=PoseStamped(); pose.header.frame_id=self.a.frame; pose.header.stamp=self.rospy.Time.from_sec(max(0.,t)); pose.pose.position.x=x; pose.pose.position.y=y; pose.pose.orientation.w=1.; msg.poses.append(pose)
        self.paths[name].publish(msg)
    def plan(self,route,seconds,prediction_used,*,stats=None,publish=True,request_id=None):
        self.plans+=1
        length=sum(math.hypot(b[1]-a[1],b[2]-a[2]) for a,b in zip(route,route[1:]))
        stats = stats or {}
        self.log.row('planning', time=self.rospy.Time.now().to_sec(), plan_id=self.plans,
                     seconds=seconds, length=length, prediction_used=prediction_used,
                     success=bool(route), request_id=request_id, reason=stats.get('reason'), expanded=stats.get('expanded'))
        self.log.rows('path',(dict(plan_id=self.plans,target_time=t,x=x,y=y) for t,x,y in route))
        if publish:
            self.publish_path('planned',route)
    def record(self,s,cmd,route,dynamic=None):
        now,x,y,yaw,tw=s
        if dynamic is not None: self.minimum=dynamic if self.minimum is None else min(self.minimum,dynamic)
        if self.last_tick is not None and math.hypot(*cmd)<.01: self.waiting+=max(0.,now-self.last_tick)
        self.last_tick=now
        truth_distance=None
        truth=self.state.get('truth')
        if truth is not None and abs(now-truth[0].header.stamp.to_sec())<.2:
            truth_distance=math.hypot(x-truth[0].point.x,y-truth[0].point.y)
            self.minimum_truth=truth_distance if self.minimum_truth is None else min(self.minimum_truth,truth_distance)
        epoch = getattr(self,'execution_epoch',None) or self.epoch
        fields = {}
        if self.a.number == 4:
            fields.update(cmd_wz=getattr(self,'angular_request',0.),active_plan_id=getattr(self,'active_plan_id',0))
        self.log.row('robot',time=now,elapsed=now-epoch,x=x,y=y,yaw=yaw,vx=tw.linear.x,vy=tw.linear.y,wz=tw.angular.z,cmd_vx=cmd[0],cmd_vy=cmd[1],distance_to_goal=math.hypot(x-self.a.goal[0],y-self.a.goal[1]),path_error=path_error(x,y,route),dynamic_distance=dynamic,truth_distance=truth_distance,plan_id=self.plans,**fields)
    def finish(self,error=None):
        self.command()
        if self.guard is not None:
            time.sleep(.1); self.guard.terminate(); self.guard.wait(timeout=5)
        epoch = getattr(self,'execution_epoch',None) or self.epoch
        summary=dict(success=self.status in ('goal_reached','observation_complete'),status=self.status,error=error,actual_length=self.length,time_to_goal=(getattr(self,'goal_time',self.rospy.Time.now().to_sec())-epoch) if self.status=='goal_reached' and epoch is not None else None,wall_duration=time.monotonic()-self.started,replans=max(0,self.plans-1),min_dynamic_distance=self.minimum,min_truth_distance=self.minimum_truth,tracking_updates=self.tracking_updates,waiting_time=self.waiting,execute=self.a.execute)
        if self.audit is not None:
            summary.update(self.audit.summary())
        summary.update(getattr(self,'navigation_summary',{}))
        self.log.save('summary',summary)
        self.log.close(); print(self.log.root)



class Tracking:

    def __init__(self, rt):

        self.rt = rt

        self.q = getattr(rt.a, 'process_noise', .1)
        self.r = rt.a.noise_std**2
        self.max_gap = getattr(rt.a, 'max_measurement_gap', 1.)
        self.filter = KalmanCV(self.q, self.r)
        self.method = selected_method(rt.a)
        self.model = PotentialForcePredictor(**potential_parameters(rt.a)) if self.method == 'potential' else None
        self.obstacles = physical_geometry(rt.a) if self.model is not None else None
        self.preference = getattr(rt.a, 'preferred_velocity', 'mean')
        self.history = deque(maxlen=5)
        self.forecast = None
        self.forecast_times = ()

        self.stamp = None
        self.estimate = None

        # Время получения последнего принятого измерения
        self.received = None

        # Параметры обработки потери объекта
        self.max_prediction_time = 1.0
        self.max_uncertainty = 0.2
        self.sigma_factor = 3.0

        # Состояние отслеживания
        self.status = 'LOST'
        self.age = math.inf
        self.sigma = math.inf

    # =====================================
    # ИЗМЕНЕНИЕ СОСТОЯНИЯ ОТСЛЕЖИВАНИЯ
    # =====================================

    def set_status(self, status):

        if self.status != status:

            self.rt.rospy.loginfo(
                'Tracking: %s -> %s',
                self.status,
                status
            )

            self.status = status

    # =====================================
    # ПРОГНОЗ ПРИ ОТСУТСТВИИ ИЗМЕРЕНИЙ
    # =====================================

    def handle_missing(self, now):

        if self.stamp is None:

            self.set_status('LOST')
            return False

        self.age = now - self.stamp

        wall_age = (
            time.monotonic() - self.received
        )

        if self.age < 0:

            self.set_status('LOST')
            return False

        self.sigma = (
            self.filter.position_uncertainty(
                self.age
            )
        )

        if (
            self.age > self.max_prediction_time
            or wall_age > self.max_prediction_time
            or self.sigma > self.max_uncertainty
        ):

            self.set_status('LOST')
            return False

        if (
            self.age <= self.rt.a.timeout
            and wall_age <= self.rt.a.timeout
        ):

            self.set_status('TRACKING')

        else:

            self.set_status('PREDICTING')

        return True

    # =====================================
    # ОБНОВЛЕНИЕ ФИЛЬТРА КАЛМАНА
    # =====================================

    def update(
        self,
        now,
        required=True,
        allow_prediction=False
    ):

        rt = self.rt

        entry = rt.state.get('measurement')

        if entry is None:

            if allow_prediction:
                return self.handle_missing(now)

            if required:
                rt.command()

            return False

        msg, received = entry

        stamp = msg.header.stamp.to_sec()

        # Измерение новее снимка одометрии
        if stamp > now:

            if allow_prediction:
                return self.handle_missing(now)

            return False

        # Проверка свежести измерения
        fresh = (
            0 < stamp <= now + 0.02
            and now - stamp <= rt.a.timeout
            and time.monotonic() - received
                <= rt.a.timeout
        )

        if not fresh:

            if allow_prediction:
                return self.handle_missing(now)

            if required:
                raise RuntimeError(
                    'stale object measurement'
                )

            return False

        # Проверка системы координат
        if msg.header.frame_id != rt.a.frame:

            raise RuntimeError(
                'measurement frame mismatch'
            )

        # Проверка временной последовательности
        if (
            self.stamp is not None
            and stamp < self.stamp
        ):

            raise RuntimeError(
                'measurement time reversed'
            )

        # Повторное измерение не корректирует фильтр
        if stamp == self.stamp:

            if time.monotonic()-self.received > rt.a.timeout and not allow_prediction:
                if required:
                    raise RuntimeError('stale object measurement')
                return False
            if allow_prediction:
                return self.handle_missing(now)

            return True

        # =================================
        # НОВОЕ ИЗМЕРЕНИЕ
        # =================================

        started = time.perf_counter()

        dt = (
            None
            if self.stamp is None
            else stamp - self.stamp
        )

        if dt is not None and (dt > self.max_gap or received-self.received > self.max_gap):
            self.filter = KalmanCV(self.q, self.r)
            self.history.clear()
            dt = None
        diagnostics = {} if getattr(rt.a,'diagnostics',False) else None
        self.estimate = self.filter.update([msg.point.x, msg.point.y],dt,diagnostics=diagnostics)
        if dt is not None:
            self.history.append(self.estimate[2:])
        self.forecast = None

        duration = (
            time.perf_counter() - started
        )

        frequency = (
            None
            if dt is None
            else 1.0 / dt
        )

        self.stamp = stamp
        self.received = received

        self.age = now - stamp

        self.sigma = (
            self.filter.position_uncertainty(
                self.age
            )
        )

        self.set_status('TRACKING')

        if diagnostics is not None:
            write_kalman_diagnostics(rt.log,stamp,1,diagnostics)
        rt.tracking_updates += 1

        x, y, vx, vy = map(
            float,
            self.estimate
        )

        # Сохранение результатов фильтрации
        rt.log.row(
            'tracking',
            time=stamp,
            measured_x=msg.point.x,
            measured_y=msg.point.y,
            estimated_x=x,
            estimated_y=y,
            vx=vx,
            vy=vy,
            seconds=duration,
            frequency=frequency,
            filter_reset=dt is None
        )

        # Одна траектория обеспечивает одинаковую интерполяцию в CSV, RViz и A*.
        started = time.perf_counter()
        planning_span = (rt.a.horizon + rt.a.lead + 2. + max(rt.a.timeout, self.max_prediction_time) + .05
                         if getattr(rt.a, 'number', 2) in (3, 4) else 3.)
        self.build_forecast(stamp+max(3., planning_span))
        rt.log.row('prediction_timing', time=stamp, seconds=time.perf_counter()-started,
                   prediction_method=self.method, coverage_seconds=self.forecast.end-stamp,
                   samples=len(self.forecast.samples))
        horizons = (*EVALUATION_HORIZONS,5.,8.) if getattr(rt.a,'number',2) == 4 else EVALUATION_HORIZONS
        for h in horizons:
            target = stamp+h
            if target > self.forecast.end:
                continue
            px, py = self.forecast.at(target)
            rt.log.row('predictions', time=stamp, target_time=target, horizon=h,
                       x=px, y=py, prediction_method=self.method)
        rt.publish_path('prediction', self.trajectory(stamp+3.).samples)
        display = getattr(rt,'track_display',None)
        if display is not None and display.subscribed():
            alternate = self.model or PotentialForcePredictor(**potential_parameters(rt.a))
            obstacles = self.obstacles if self.model else physical_geometry(rt.a)
            desired = preferred_velocity((vx,vy),self.history,self.preference)
            routes = {'kalman': [(stamp,x,y),(stamp+4.,x+4.*vx,y+4.*vy)],
                      'potential': alternate.predict(self.estimate,stamp,4.,obstacles,desired)}
            display.publish(stamp,[(1,self.estimate,(msg.point.x,msg.point.y),self.status,routes)])

        return True

    # =====================================
    # ПРОГНОЗ ТРАЕКТОРИИ ПРЕПЯТСТВИЯ
    # =====================================

    def build_forecast(self, end):
        """Кэш для одной принятой оценки и неизменной геометрии сцены."""
        x, y, vx, vy = map(float, self.estimate)
        dt = end-self.stamp
        if self.model is not None:
            desired = preferred_velocity((vx, vy), self.history, self.preference)
            samples = self.model.predict((x, y, vx, vy), self.stamp, dt, self.obstacles, desired)
        else:
            if self.method == 'stationary':
                vx = vy = 0.
            samples = [(self.stamp, x, y), (end, x+vx*dt, y+vy*dt)]
        self.forecast = Trajectory(samples)
        self.forecast_times = tuple(sample[0] for sample in samples)

    def trajectory(self, end):
        """Возвращает реально рассчитанный прогноз до запрошенного момента."""
        if self.stamp is None or not self.stamp < end:
            raise ValueError('prediction end must follow the estimate')
        if self.forecast is None:
            self.build_forecast(end)
        if end > self.forecast.end:
            raise ValueError('requested end exceeds prediction coverage')
        if end == self.forecast.end:
            return self.forecast
        i = bisect_left(self.forecast_times, end)
        return Trajectory(self.forecast.samples[:i]+[(end, *self.forecast.at(end))])

    # =====================================
    # ДОПОЛНИТЕЛЬНЫЙ ЗАЩИТНЫЙ РАДИУС
    # =====================================

    def uncertainty_margin(self, future=0.0):

        if self.status == 'LOST':
            return math.inf

        if self.status == 'TRACKING':
            return 0.0

        sigma = (
            self.filter.position_uncertainty(
                self.age + future
            )
        )

        return self.sigma_factor * sigma



# def follow_static(route, x, y, index):
#     while index < len(route)-1 and math.hypot(
#         route[index][1]-x,
#         route[index][2]-y
#     ) < .055:
#         index += 1

#     return (
#         1.2 * (route[index][1]-x),
#         1.2 * (route[index][2]-y),
#         index
#     )

# def follow_static(route, x, y, index):
#     lookahead = 0.4  # расстояние упреждения, м

#     # Переключаемся на следующие точки маршрута,
#     # пока текущая находится достаточно близко
#     while index < len(route) - 1:
#         distance = math.hypot(
#             route[index][1] - x,
#             route[index][2] - y
#         )

#         if distance >= lookahead:
#             break

#         index += 1

#     vx = 1.2 * (route[index][1] - x)
#     vy = 1.2 * (route[index][2] - y)

#     return vx, vy, index

def follow_static(route, x, y, index):
    # Расстояние переключения на следующую точку
    threshold = 0.055

    while index < len(route) - 1:
        distance = math.hypot(
            route[index][1] - x,
            route[index][2] - y
        )

        if distance >= threshold:
            break

        index += 1

    dx = route[index][1] - x
    dy = route[index][2] - y
    distance = math.hypot(dx, dy)

    if distance < 1e-6:
        return 0.0, 0.0, index

    # Нормализуем направление движения
    vx = dx / distance
    vy = dy / distance

    # Постоянная скорость на промежуточных участках
    speed = 0.15

    # Плавное замедление только у конечной цели
    if index == len(route) - 1:
        speed = min(speed, 1.2 * distance)

    return vx * speed, vy * speed, index


def run_main(main,number):
    import rospy
    a=arguments(number); rospy.init_node('experiment_'+str(number)); rt=None
    try:
        rt=Runtime(a); main(rt)
    except (Exception,KeyboardInterrupt) as exc:
        import traceback
        traceback.print_exc()
        if rt is not None: rt.status='error'; rt.finish(str(exc))
        else: raise
        raise SystemExit(1)
    else: rt.finish()
