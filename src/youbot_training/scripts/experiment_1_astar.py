#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker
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

            stats = {} if a.diagnostics else None
            expanded = [] if a.diagnostics else None
            cells = astar(
                rt.grid,
                rt.grid.cell(x, y),
                rt.grid.cell(*a.goal),stats=stats,expanded_nodes=expanded
            )

            route = [(now, *rt.grid.world(c)) for c in cells]

            if route:
                route.append((now, *a.goal))

            rt.plan(route,time.perf_counter()-started,False,stats=stats)
            rt.publish_path('initial',route)
            if expanded:
                world = [rt.grid.world(cell) for cell,_ in expanded]
                rt.log.rows('astar_expanded',(
                    dict(plan_id=rt.plans,order=i,cell_x=cell[0],cell_y=cell[1],cost=cost,x=px,y=py)
                    for i,((cell,cost),(px,py)) in enumerate(zip(expanded,world),1)))
                search_pub = rt.rospy.Publisher('/experiment/astar_search',Marker,queue_size=1,latch=True)
                marker = Marker()
                marker.header.frame_id = a.frame
                marker.ns = 'expanded_nodes'
                marker.type = Marker.POINTS
                marker.pose.orientation.w = 1.
                marker.scale.x = marker.scale.y = .65*rt.grid.res
                search_points = [Point(px,py,.025) for px,py in world]
                search_colors = [ColorRGBA(f,.35,1.-f,.85)
                                 for f in (i/max(1,len(world)-1) for i in range(len(world)))]

            if not route:
                raise RuntimeError('no static route')

            for remaining in range(10, 0, -1):
                if expanded:
                    count = math.ceil(len(expanded)*(11-remaining)/10)
                    marker.points,marker.colors = search_points[:count],search_colors[:count]
                    search_pub.publish(marker)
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
