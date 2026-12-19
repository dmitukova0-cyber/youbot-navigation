#!/usr/bin/env python3
"""Experiment 2: independent straight robot motion and Kalman tracking."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time
from experiment_common import run_main, Tracking


def experiment(rt):
    a=rt.a; tracking=Tracking(rt); route=[(0.,*a.start),(0.,*a.goal)]
    if getattr(a,'stationary_robot',False):
        route = [(0.,*a.start)]
        rt.plan(route,0.,False)
        start = None
        while rt.live():
            s = rt.snapshot()
            if s is None:
                continue
            now = s[0]
            if start is None:
                start = now
            rt.command()
            if not a.without_person:
                tracking.update(now,required=False)
            rt.record(s,(0.,0.),route)
            if now-start >= a.observation_duration:
                rt.status = 'observation_complete'
                return
            time.sleep(.05)
        rt.status = 'timeout_or_interrupted'
        return
    rt.plan(route,0.,False)
    dx,dy=a.goal[0]-a.start[0],a.goal[1]-a.start[1]; length=math.hypot(dx,dy)
    if length==0: raise ValueError('start equals goal')
    ux,uy=dx/length,dy/length
    while rt.live():
        s=rt.snapshot()
        if s is None: continue
        now,x,y,yaw,tw=s
        # The tracker never changes the reference line or the commanded velocity.
        if not a.without_person: tracking.update(now,required=False)
        remaining=(a.goal[0]-x)*ux+(a.goal[1]-y)*uy
        cross=(x-a.start[0])*(-uy)+(y-a.start[1])*ux
        if abs(cross)>a.max_error: raise RuntimeError('straight-line tracking error')
        if math.hypot(x-a.goal[0],y-a.goal[1])<.08:
            rt.record(s,(0.,0.),route); rt.status='goal_reached'; return
        speed=min(a.max_speed,max(0.,remaining))
        cmd=rt.command(speed*ux+cross*uy,speed*uy-cross*ux,yaw)
        rt.record(s,cmd,route); time.sleep(.05)
    rt.status='timeout_or_interrupted'

if __name__=='__main__': run_main(experiment,2)
