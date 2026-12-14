#!/usr/bin/env python3
"""Isolated local Gazebo runs; never connects to the real robot ROS master."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiments',nargs='+',choices=['1','2','3','baseline'])
    p.add_argument('--output',type=Path,default=Path('experiment_results/validation'))
    p.add_argument('--port',type=int,default=11329)
    p.add_argument('--duration',type=int,default=100)
    a=p.parse_args(); a.output=a.output.resolve()
    for port in (a.port,a.port+20):
        s=socket.socket(); s.settimeout(.3)
        if s.connect_ex(('127.0.0.1',port))==0: raise RuntimeError('Port %d already in use; stop the existing test first'%port)
        s.close()
    env=dict(os.environ,ROS_MASTER_URI='http://localhost:'+str(a.port),ROS_HOSTNAME='localhost',ROS_HOME='/tmp/youbot_experiments_ros',ROS_LOG_DIR='/tmp/youbot_experiments_ros/log',GAZEBO_MASTER_URI='http://localhost:'+str(a.port+20),GAZEBO_MODEL_DATABASE_URI='')
    env.pop('ROS_IP',None)
    failed=False
    for selected in a.experiments:
        number=3 if selected=='baseline' else int(selected)
        name={1:'astar',2:'kalman',3:'astar_kalman'}[number]
        out=a.output/selected; out.mkdir(parents=True,exist_ok=True)
        before=set(out.glob('*/summary.json'))
        command=['roslaunch','-p',str(a.port),'youbot_training','experiment_%d_%s.launch'%(number,name),'gui:=false','execute:=true','duration:='+str(a.duration),'output:='+str(out)]
        if selected=='baseline': command+=['no_prediction:=true']
        with (out/'gazebo_launch.log').open('w') as log:
            proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            summary=None; started=time.monotonic()
            try:
                while time.monotonic()-started<a.duration+20 and proc.poll() is None:
                    candidates=set(out.glob('*/summary.json'))-before
                    if candidates:
                        summary=json.loads(next(iter(candidates)).read_text()); break
                    time.sleep(.5)
            finally:
                if proc.poll() is None: os.killpg(proc.pid,signal.SIGINT)
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM); proc.wait(timeout=10)
            print(selected,json.dumps(summary),flush=True)
            failed=failed or summary is None or not summary['success']
        time.sleep(3)
    raise SystemExit(int(failed))

if __name__=='__main__': main()
