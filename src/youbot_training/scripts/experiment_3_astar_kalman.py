#!/usr/bin/env python3
"""Experiment 3: Kalman predictions constrain space-time A* and timed execution."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time
from experiment_common import run_main, Tracking
from youbot_training.planning import space_time_astar, Trajectory, segment_safe


def experiment(rt):
    a=rt.a; tracking=Tracking(rt); route=[]; next_plan=-math.inf
    radius=a.robot_radius+a.object_radius+a.max_error
    while rt.live():
        s=rt.snapshot()
        if s is None: continue
        now,x,y,yaw,tw=s
        if not tracking.update(now):
            rt.command(); time.sleep(.05); continue
        obstacle=tracking.trajectory(now+a.horizon+a.lead+2.)
        obj=obstacle.at(now); distance=math.hypot(x-obj[0],y-obj[1])
        if math.hypot(x-a.goal[0],y-a.goal[1])<.08:
            rt.record(s,(0.,0.),route,distance); rt.status='goal_reached'; return
        if distance<=radius:
            rt.command(); route=[]; rt.record(s,(0.,0.),route,distance); time.sleep(.05); continue
        if now>=next_plan or not route:
            rt.command(); started=time.perf_counter(); t0=now+a.lead
            cells=space_time_astar(rt.grid,rt.grid.cell(x,y),rt.grid.cell(*a.goal),[obstacle],t0,a.step,a.max_speed*.7,a.horizon,radius,max_expansions=50000)
            route=[(t0+k*a.step,*rt.grid.world((cx,cy))) for cx,cy,k in cells]
            if route:
                end=route[-1]
                arrival=end[0]+max(a.step,math.hypot(end[1]-a.goal[0],end[2]-a.goal[1])/(a.max_speed*.7))
                if segment_safe(end[1:],a.goal,end[0],arrival,[obstacle],radius):
                    route.append((arrival,*a.goal))
                else: route=[]
            # Holding still until the scheduled start must also be collision-free.
            if not segment_safe((x,y),(x,y),now,t0,[obstacle],radius): route=[]
            rt.plan(route,time.perf_counter()-started,not a.no_prediction)
            next_plan=now+a.replan_period+a.lead
            rt.record(s,(0.,0.),route,distance)
            if not route: time.sleep(.15)
            continue
        vx=vy=0.
        if len(route)>1:
            scheduled=Trajectory(route)
            if now>=scheduled.end:
                route=[]
            elif now>=scheduled.start:
                target=scheduled.at(now); future=min(now+.15,scheduled.end); look=scheduled.at(future)
                if math.hypot(x-target[0],y-target[1])>a.max_error or not segment_safe((x,y),look,now,future,[obstacle],radius):
                    rt.command(); route=[]; continue

                vx = (
                    (look[0] - target[0]) / (future - now)
                    + 1.5 * (target[0] - x)
                )

                vy = (
                    (look[1] - target[1]) / (future - now)
                    + 1.5 * (target[1] - y)
                )
                
            else:
                # Centre the robot within its starting grid cell before timed departure.
                vx,vy=1.5*(route[0][1]-x),1.5*(route[0][2]-y)
        cmd=rt.command(vx,vy,yaw); rt.record(s,cmd,route,distance); time.sleep(.05)
    rt.status='timeout_or_interrupted'

if __name__=='__main__': run_main(experiment,3)
