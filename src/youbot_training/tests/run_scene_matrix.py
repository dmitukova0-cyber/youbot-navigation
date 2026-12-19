#!/usr/bin/env python3
"""Run the same Gazebo experiment through three navigation modes on localhost."""
import argparse
import itertools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

SCENES = ('original', 'near_wall', 'corridor', 'multi_static', 'two_dynamic',
          'multi_dynamic', 'complex', 'occlusion', 'replanning')
METHODS = ('no_prediction', 'kalman', 'potential')


def stop_launch(process):
    for signum, timeout in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if process.poll() is not None:
            return
        os.killpg(process.pid, signum)
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass


def run_trial(root, scene, method, seed, duration, env, attempt=1, lidar_layout="front"):
    case = root / scene / method / str(seed)
    if attempt > 1:
        case = case / f"attempt_{attempt}"
    case.mkdir(parents=True)
    command = ['roslaunch', 'youbot_training', 'experiment_4_astar_kalman_lidar.launch',
               'gui:=false', 'rviz:=false', 'execute:=true', f'duration:={duration}',
               f'lidar_layout:={lidar_layout}',
               f'output:={case}', f'seed:={seed}',
               f'prediction_method:={"kalman" if method == "no_prediction" else method}',
               f'no_prediction:={"true" if method == "no_prediction" else "false"}']
    command.append(f'scene:={scene}')
    (case/'launch.json').write_text(json.dumps(command, indent=2))
    summary_path = None
    with (case/'gazebo.log').open('w') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        started = time.monotonic()
        try:
            while time.monotonic()-started < duration+25 and process.poll() is None:
                for path in case.glob('experiment_*/summary.json'):
                    try:
                        json.loads(path.read_text())
                    except (OSError, ValueError):
                        continue
                    summary_path = path
                    break
                if summary_path:
                    break
                time.sleep(.25)
        finally:
            stop_launch(process)
    error = json.loads(summary_path.read_text()).get('error') if summary_path else 'missing_summary'
    infrastructure = (error == 'no odometry' or error == 'missing_summary'
                      or (isinstance(error,str) and error.startswith('stale odometry:')))
    return dict(scene=scene, method=method, seed=seed, attempt=attempt,
                infrastructure_error=error if infrastructure else None, exit_code=process.returncode,
                status='recorded' if summary_path else 'missing_summary',
                summary=str(summary_path.relative_to(root)) if summary_path else None,
                log=str((case/'gazebo.log').relative_to(root)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--cases', nargs='+', metavar='SCENE:METHOD:SEED',
                        help='Run specific tuples instead of the full product')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--duration', type=float, default=180)
    parser.add_argument('--ros-port', type=int, default=11329)
    parser.add_argument('--gazebo-port', type=int, default=11349)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--lidar-layout', choices=('surround','front'), default='front')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.attempts < 1:
        parser.error("attempts must be at least one")
    cases = itertools.product(args.scenes,args.methods,args.seeds)
    if args.cases:
        cases = []
        for case in args.cases:
            try:
                scene,method,seed = case.split(':')
                assert scene in SCENES and method in METHODS
                cases.append((scene,method,int(seed)))
            except (ValueError,AssertionError):
                parser.error(f'invalid trial tuple {case}')
        if len(set(cases)) != len(cases):
            parser.error('duplicate trial tuples')
    for port in (args.ros_port, args.gazebo_port):
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1', port)) == 0:
                parser.error(f'local port {port} is already occupied')
    args.output.mkdir(parents=True)
    env = dict(os.environ, ROS_MASTER_URI=f'http://127.0.0.1:{args.ros_port}',
               GAZEBO_MASTER_URI=f'http://127.0.0.1:{args.gazebo_port}',
               ROS_HOSTNAME='127.0.0.1', GAZEBO_IP='127.0.0.1', IGN_IP='127.0.0.1',
               ROS_LOG_DIR=str(args.output/'ros_logs'))
    env.pop('ROS_IP', None)
    missing = False
    with (args.output/'runs.jsonl').open('x') as manifest:
        for scene,method,seed in cases:
            for attempt in range(1,args.attempts+1):
                row = run_trial(args.output,scene,method,seed,args.duration,env,attempt,args.lidar_layout)
                line = json.dumps(row)
                manifest.write(line+'\n')
                manifest.flush()
                print(line,flush=True)
                time.sleep(2.)
                if not row['infrastructure_error']:
                    break
            missing |= row['summary'] is None
    return int(missing)


if __name__ == '__main__':
    raise SystemExit(main())
