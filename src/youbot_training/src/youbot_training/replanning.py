"""Shared geometric and timed-route decisions for rolling execution."""

import math

from youbot_training.planning import (
    EXACT_START, Trajectory, astar, grid_segment_free, segment_safe, space_time_astar,
)


def path_length(route):
    return sum(math.dist(a[1:],b[1:]) for a,b in zip(route,route[1:]))


def rolling_route(grid,start,goal,t0,step,speed,horizon,obstacles,radius,cancelled=None,speeds=None):
    """Find a safe route to the goal or an endpoint within fresh forecast coverage."""
    stats = {}
    cells = space_time_astar(
        grid,grid.cell(*start),grid.cell(*goal),obstacles,t0,step,speed,horizon,
        radius,max_expansions=50000,stats=stats,cancelled=cancelled,
        allow_partial=True,start_position=start,speeds=speeds,
    )
    route = [(t0+k*step,*(start if (x,y)==EXACT_START else grid.world((x,y))))
             for x,y,k in cells]
    if route and stats['reason']=='success':
        stamp,*xy = route[-1]
        delta = math.dist(xy,goal)
        arrival = stamp+delta/speed
        end = min(t0+horizon,min((obj.end for obj in obstacles),default=math.inf))
        if delta < 1e-8:
            return route,stats
        if (arrival <= end and grid_segment_free(grid,xy,goal)
                and segment_safe(xy,goal,stamp,arrival,obstacles,radius)
                and segment_safe(goal,goal,arrival,end,obstacles,radius)):
            route.append((arrival,*goal))
        else:
            stats['reason'] = 'partial'
    return route,stats


def route_issue(grid,route,position,now,horizon,obstacles,radius,max_error):
    """Validate the remaining route within the available forecast time."""
    if route is None or now>=route.end:
        return 'route_expired'
    if math.dist(position,route.at(max(now,route.start)))>max_error:
        return 'tracking_error'
    until = min(route.end,now+horizon)
    if until < route.start:
        return 'route_not_started'
    previous,stamp = position,now
    points = [p for p in route.samples if now < p[0] < until]
    points.append((until,*route.at(until)))
    for t,x,y in points:
        if not grid_segment_free(grid,previous,(x,y)):
            return 'static_conflict'
        if not segment_safe(previous,(x,y),stamp,t,obstacles,radius):
            return 'predicted_conflict'
        previous,stamp = (x,y),t
    if stamp < now+horizon and not segment_safe(previous,previous,stamp,now+horizon,obstacles,radius):
        return 'predicted_conflict'
    return None


def remaining_cost(grid,route,now,goal,speed):
    """Use the original distance and time weights for comparing overlapping plans."""
    if route is None or now>=route.end:
        return math.inf
    points = [(max(now,route.start),*route.at(max(now,route.start)))]
    points.extend(p for p in route.samples if p[0]>points[0][0])
    tail = astar(grid,grid.cell(*points[-1][1:]),grid.cell(*goal))
    if not tail:
        return math.inf
    distance = sum(math.dist(grid.world(a),grid.world(b)) for a,b in zip(tail,tail[1:]))
    return path_length(points)+distance+.1*(route.end-points[0][0]+distance/speed)


def timed_velocity(route,position,now,speed,gain=2.):
    """Track a continuous reference and preserve explicitly scheduled waits."""
    if now < route.start or now>=route.end:
        return (0.,0.)
    target = route.at(now)
    look_time = min(route.end,now+.12)
    look = route.at(look_time)
    dt = look_time-now
    velocity = tuple((b-a)/dt+gain*(a-x) for x,a,b in zip(position,target,look))
    norm = math.hypot(*velocity)
    return tuple(v*min(1.,speed/norm) for v in velocity) if norm else velocity


def bounded_prediction(last,now,deadline,end,margin):
    """Continue the last prediction without extrapolating past its trusted interval."""
    bound = min(deadline,last.end)
    samples = [(now,*last.at(min(now,bound)))]
    until = min(bound,end)
    if now < until:
        samples.extend(p for p in last.samples if now<p[0]<until)
        samples.append((until,*last.at(until)))
    if samples[-1][0]<end:
        samples.append((end,*samples[-1][1:]))
    return Trajectory(samples,margin=margin)


def departed_from_track(forecast,route,position,yaw,now,radius):
    """Certify that the current route leaves a rear obstacle outside its swept area."""
    if route is None or not route.start<=now<route.end:
        return False
    center = forecast.at(now)
    offset = tuple(p-o for p,o in zip(position,center))
    heading = math.cos(yaw),math.sin(yaw)
    if sum(a*b for a,b in zip(offset,heading)) <= 0.:
        return False
    future = [p for p in route.samples if p[0]>now]
    direction = next((tuple(v-p for v,p in zip(point[1:],position)) for point in future
                      if math.dist(point[1:],position)>.02),None)
    if direction is None or sum(a*b for a,b in zip(offset,direction))<=0.:
        return False
    # A longer committed route can curve behind the robot. Check each segment
    # against both the remaining forecast and the unresolved terminal position.
    if route.end>forecast.end:
        forecast = Trajectory([*forecast.samples,(route.end,*forecast.samples[-1][1:])],
                              margin=forecast.margin)
    current = (now,*position)
    for endpoint in future:
        if not segment_safe(current[1:],endpoint[1:],current[0],endpoint[0],(forecast,),radius):
            return False
        current = endpoint
    return True


def safe_scan_turn(position,now,angle,lead,obstacles,radius):
    """A scan turn holds the same footprint until the next executable plan."""
    turn_time = abs(angle)/.65+.20
    return segment_safe(position,position,now,now+turn_time+lead,obstacles,radius)


def handoff_anchor(route,position,start,continues):
    if continues and route is not None and route.start<=start<route.end:
        return route.at(start)
    return position


def require_cost_improvement(global_issue,continuation,trigger,hold_safe):
    urgent = trigger in (
        'new_obstacle', 'predicted_conflict', 'unsafe_hold'
    ) and not hold_safe
    return not (global_issue or continuation or urgent)
