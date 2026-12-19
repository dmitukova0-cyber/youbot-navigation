#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time
from experiment_common import run_main, follow_static
from youbot_training.planning import astar


def experiment(rt):
    a = rt.a
    route = []
    index = 0
    while rt.live():
        s=rt.snapshot()
        if s is None: 
            continue
        now,x,y,yaw,tw=s 
        if not route:
            rt.command()
            started = time.perf_counter()

            cells = astar(
                rt.grid,
                rt.grid.cell(x, y),
                rt.grid.cell(*a.goal)
            )

            route = [(now, *rt.grid.world(c)) for c in cells]

            if route:
                route.append((now, *a.goal))

            rt.plan(route, time.perf_counter()-started, False)

            if not route:
                raise RuntimeError('no static route')

            for remaining in range(10, 0, -1):
                rt.rospy.loginfo("START IN %d SEC", remaining)
                deadline = time.monotonic() + 1.0

                while time.monotonic() < deadline:
                    if rt.rospy.is_shutdown():
                        return
                    rt.command()
                    time.sleep(0.05)

            rt.rospy.loginfo("START MOVEMENT")

            continue
        if math.hypot(
            x - a.goal[0],
            y - a.goal[1]
        ) < .08:
            rt.record(s, (0., 0.), route)
            rt.status = 'goal_reached'
            return
            
        vx,vy,index = follow_static(route,x,y,index)
        
        cmd = rt.command(vx,vy,yaw); 

        rt.record(s,cmd,route)
        time.sleep(.05)
    rt.status='timeout_or_interrupted'

if __name__=='__main__': run_main(experiment,1)
