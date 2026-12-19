"""Shared geometric and timed-route decisions for rolling execution."""

import math

from youbot_training.motion_profile import MotionProfile, ProfiledPath, cruise_profile

from youbot_training.planning import (
    EXACT_START, Trajectory, astar, grid_segment_free, motion_segment_safe, segment_safe, space_time_astar,
)


def path_length(route):
    return sum(math.dist(a[1:],b[1:]) for a,b in zip(route,route[1:]))


def rolling_route(grid,start,goal,t0,step,speed,horizon,obstacles,radius,cancelled=None,speeds=None,motion_limits=None,budget_expired=None,
                  continuous=False,initial_velocity=(0.,0.)):
    """Find a safe route to the goal or an endpoint within fresh forecast coverage."""
    stats = {}
    search_limits = None if continuous else motion_limits
    cells = space_time_astar(
        grid,grid.cell(*start),grid.cell(*goal),obstacles,t0,step,speed,horizon,
        radius,max_expansions=50000,stats=stats,cancelled=cancelled,
        allow_partial=True,start_position=start,speeds=speeds,motion_limits=search_limits,budget_expired=budget_expired,
    )
    route = [(t0+k*step,*(start if (x,y)==EXACT_START else grid.world((x,y))))
             for x,y,k in cells]
    if continuous:
        if len(cells)>1 and cells[1][:2]==grid.cell(*start) and math.dist(route[0][1:],route[1][1:])<1e-8:
            del route[1]  # entering the exact same grid centre is virtual
        if len(route)>1 and math.hypot(*initial_velocity)>1e-8 and route[0][1:]==route[1][1:]:
            stats['reason'] = 'moving_before_wait'
            return [],stats
        end = min(t0+horizon,min((obj.end for obj in obstacles),default=math.inf))
        if route and stats['reason']=='success' and math.dist(route[-1][1:],goal)>1e-8:
            stamp,*point = route[-1]
            if grid_segment_free(grid,point,goal):
                route.append((stamp+math.dist(point,goal)/speed,*goal))
        for count in range(len(route),max(1,len(route)-6),-1):
            if cancelled is not None and cancelled():
                stats['reason'] = 'cancelled'
                return [],stats
            path = cruise_profile(route[:count],speed,motion_limits,initial_velocity=initial_velocity)
            if (len(path)>1 and path[-1][0]<=end+1e-8 and
                    not route_issue(grid,Trajectory(path),start,t0,end-t0,obstacles,radius,0.)):
                if math.dist(path[-1][1:],goal)>1e-8:
                    stats['reason'] = 'partial'
                return path,stats
        if route:
            stats['reason'] = 'cruise_profile_conflict'
        return [],stats
    if route and stats['reason']=='success':
        stamp,*xy = route[-1]
        delta = math.dist(xy,goal)
        duration = (MotionProfile.for_edge(delta,speed,*motion_limits,step).duration
                    if motion_limits else delta/speed)
        arrival = stamp+duration
        end = min(t0+horizon,min((obj.end for obj in obstacles),default=math.inf))
        check = (motion_segment_safe(xy,goal,stamp,arrival,obstacles,radius,motion_limits)
                 if motion_limits and delta and arrival<=end else
                 segment_safe(xy,goal,stamp,arrival,obstacles,radius))
        if delta>1e-8:
            if (arrival <= end and grid_segment_free(grid,xy,goal) and check
                    and segment_safe(goal,goal,arrival,end,obstacles,radius)):
                route.append((arrival,*goal))
            else:
                stats['reason'] = 'partial'
    if motion_limits and route:
        profiled = ProfiledPath(route[0],motion_limits)
        for t,x,y in route[1:]:
            profiled.append_motion((x,y),t)
        route = profiled
    return route,stats


def initial_profile(points,t0,step,speed,limits):
    """Retain the A* geometry and merge collinear cells before timing it."""
    corners = [points[0]]
    previous = points[0]
    for point in points[1:]:
        a = tuple(x-y for x,y in zip(previous,corners[-1]))
        b = tuple(x-y for x,y in zip(point,previous))
        if (math.hypot(*a)>1e-7 and
                (abs(a[0]*b[1]-a[1]*b[0])>1e-7 or a[0]*b[0]+a[1]*b[1]<=0
                 or math.dist(corners[-1],point)>.81)):
            corners.append(previous)
        previous = point
    corners.append(previous)
    profile = ProfiledPath((t0,*corners[0]),limits)
    for point in corners[1:]:
        length = math.dist(profile[-1][1:],point)
        if length>1e-7:
            t0 += MotionProfile.for_edge(length,speed,*limits,step).duration
            profile.append_motion(point,t0)
    return profile


def limit_velocity(previous,desired,dt,limits):
    delta = tuple(v-u for u,v in zip(previous,desired))
    norm = math.hypot(*delta)
    braking = sum(u*d for u,d in zip(previous,delta))<0.
    turn = abs(previous[0]*desired[1]-previous[1]*desired[0])>1e-7
    reverse = sum(u*v for u,v in zip(previous,desired))<0.
    # A simultaneous direction/speed correction stays within both limits.
    rate = (min(limits) if braking and (turn or reverse)
            else limits[1] if braking else limits[0])
    fraction = min(1.,rate*dt/norm) if norm else 1.
    return tuple(u+d*fraction for u,d in zip(previous,delta))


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
        if not segment_safe(previous,(x,y),stamp,t,obstacles,radius+route.chord_error):
            return 'predicted_conflict'
        previous,stamp = (x,y),t
    if stamp < now+horizon and not segment_safe(previous,previous,stamp,now+horizon,obstacles,radius):
        return 'predicted_conflict'
    return None


def remaining_cost(grid,route,now,goal,speed):
    """Compare plans using distance and elapsed time."""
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
    if route.waiting_at(now):
        return (0.,0.)
    target = route.at(now)
    feedforward = route.velocity_at(now)
    velocity = tuple(v+gain*(a-x) for x,a,v in zip(position,target,feedforward))
    norm = math.hypot(*velocity)
    if route.stops:
        brake = route.samples.motion_limits[1]
        if route.end-now<=max(.5,2.*speed/brake):
            speed = min(speed,math.sqrt(2.*brake*math.dist(position,route.samples[-1][1:])))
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


def track_relevance(forecast,route,position,now,radius,robot_velocity=None):
    """Classify a missed detection using relative motion and the committed route."""
    if route is None or not route.start<=now<route.end:
        return 'no_active_route'
    if not forecast.start<=now<forecast.end:
        return 'prediction_coverage'
    center = forecast.at(now)
    offset = tuple(o-p for p,o in zip(position,center))
    distance = math.hypot(*offset)
    clearance = radius+route.chord_error
    if distance<=clearance+forecast.margin:
        return 'inside_clearance'

    ego_velocity = route.velocity_at(now) if robot_velocity is None else robot_velocity
    relative = tuple(o-v for o,v in zip(forecast.velocity_at(now),ego_velocity))
    radial_speed = sum(a*b for a,b in zip(offset,relative))/distance
    if radial_speed < -.01:
        return 'closing'
    probe = min(now+.65,route.end,forecast.end)
    separation = math.dist(forecast.at(probe),route.at(probe))
    if separation < distance-1e-6:
        return 'predicted_closing'

    # Keep the uncertainty margin for the entire route, including any bends
    # after the bounded prediction ends.
    if route.end>forecast.end:
        forecast = Trajectory([*forecast.samples,(route.end,*forecast.samples[-1][1:])],
                              margin=forecast.margin)
    current = (now,*position)
    for endpoint in route.samples:
        if endpoint[0]<=now:
            continue
        if not segment_safe(current[1:],endpoint[1:],current[0],endpoint[0],(forecast,),clearance):
            return 'route_conflict'
        current = endpoint
    if not segment_safe(current[1:],current[1:],current[0],forecast.end,(forecast,),clearance):
        return 'terminal_conflict'
    if radial_speed<=.01 and separation<=distance+1e-6:
        return 'no_separation'
    return 'departing_clear'


def departed_from_track(forecast,route,position,now,radius):
    return track_relevance(forecast,route,position,now,radius)=='departing_clear'


def safe_scan_turn(position,now,angle,lead,obstacles,radius):
    """A scan turn holds the same footprint until the next executable plan."""
    turn_time = abs(angle)/.65+.20
    return segment_safe(position,position,now,now+turn_time+lead,obstacles,radius)


def handoff_anchor(route,position,start,continues):
    if continues and route is not None and route.start<=start<route.end:
        return route.at(start)
    return position


def reverses_course(active,candidate,now):
    """Ignore tiny setpoint changes and detect opposed initial travel directions."""
    directions = []
    for route in (active,candidate):
        start = route.at(max(now,route.start))
        end = route.at(min(route.end,max(now,route.start)+1.5))
        direction = tuple(b-a for a,b in zip(start,end))
        if math.hypot(*direction)<.10:
            return False
        directions.append(direction)
    a,b = directions
    return sum(u*v for u,v in zip(a,b)) < -.5*math.hypot(*a)*math.hypot(*b)


def require_cost_improvement(global_issue,continuation,trigger,hold_safe):
    urgent = trigger in ('new_obstacle','predicted_conflict','unsafe_hold') and not hold_safe
    return not (global_issue or continuation or urgent)


def _speed_within(a,b,c,maximum,depth=7):
    """Bound a quadratic velocity curve by subdivision of its control hull."""
    if max(math.hypot(*v) for v in (a,b,c))<=maximum+1e-8:
        return True
    if depth==0 or max(math.hypot(*v) for v in (a,c))>maximum+1e-8:
        return False
    ab = tuple((u+v)*.5 for u,v in zip(a,b))
    bc = tuple((u+v)*.5 for u,v in zip(b,c))
    mid = tuple((u+v)*.5 for u,v in zip(ab,bc))
    return (_speed_within(a,ab,mid,maximum,depth-1)
            and _speed_within(mid,bc,c,maximum,depth-1))


def moving_connector(start,velocity,end,t0,duration,maximum,limits):
    """Holonomic cubic with continuous initial velocity and a stopped endpoint."""
    middle = tuple(3.*(b-a)/duration-v for a,b,v in zip(start,end,velocity))
    acceleration = 2./duration*max(math.dist(middle,velocity),math.hypot(*middle))
    if acceleration>min(limits) or not _speed_within(velocity,middle,(0.,0.),maximum):
        return None
    route = ProfiledPath((t0,*start),limits)
    route.velocities[0] = tuple(velocity)
    route.stops.clear()
    count = math.ceil(duration/.10)
    for i in range(1,count+1):
        u = i/count
        position = tuple(a+(b-a)*u*u*(3.-2.*u)+v*duration*u*(1.-u)**2
                         for a,b,v in zip(start,end,velocity))
        route.append((t0+u*duration,*position))
        route.velocities.append(tuple(v*(1.-u)**2+2.*w*u*(1.-u) for v,w in zip(velocity,middle)))
    route.stops.append(route[-1][0])
    return route


def clear_lidar_segment(a,b,points,radius):
    dx,dy = b[0]-a[0],b[1]-a[1]
    length = dx*dx+dy*dy
    for px,py in points:
        ox,oy = px-a[0],py-a[1]
        u = max(0.,min(1.,(ox*dx+oy*dy)/length)) if length else 0.
        if (ox-u*dx)**2+(oy-u*dy)**2<=radius**2:
            return False
    return True


def lateral_escape(grid,start,velocity,goal,now,horizon,maximum,limits,
                   obstacles,radius,lidar_points,lidar_radius,interrupt,*,evasive=True,continuous=False):
    """Try bounded side and diagonal departures, including a safe stop at the end."""
    if math.hypot(*velocity)>maximum+1e-8:
        return None
    angle = math.atan2(goal[1]-start[1],goal[0]-start[0])
    end = min(now+horizon,min((obj.end for obj in obstacles),default=math.inf))
    offsets = (0,-35,35,-60,60,-90,90,-120,120) if evasive else (0,-35,35,-65,65,-90,90)
    for distance in (.55,.85,1.15,1.45,1.70):
        for offset in offsets:
            if interrupt():
                return None
            direction = angle+math.radians(offset)
            target = start[0]+distance*math.cos(direction),start[1]+distance*math.sin(direction)
            if not grid.free(grid.cell(*target)):
                continue
            fixed_path = (cruise_profile([(now,*start),(now+distance/maximum,*target)],
                                         maximum,limits,initial_velocity=velocity) if continuous else None)
            duration = fixed_path[-1][0]-now if fixed_path else max(.75,distance/maximum)
            while now+duration+.25<=end+1e-9:
                if interrupt():
                    return None
                if segment_safe(target,target,now+duration,end,obstacles,radius):
                    path = fixed_path if continuous else moving_connector(
                        start,velocity,target,now,duration,maximum,limits)
                    if path is not None:
                        curve = Trajectory(path)
                        issue = route_issue(grid,curve,start,now,end-now,obstacles,radius,0.)
                        if not issue:
                            padding = curve.chord_error
                            shifts = ((padding,padding),(padding,-padding),(-padding,padding),(-padding,-padding))
                            segments = [(a[1:],b[1:]) for a,b in zip(path,path[1:])]
                            if all(not interrupt() and clear_lidar_segment(a,b,lidar_points,lidar_radius+padding)
                                   and all(grid_segment_free(grid,(a[0]+dx,a[1]+dy),(b[0]+dx,b[1]+dy))
                                           for dx,dy in shifts) for a,b in segments):
                                return path
                if continuous:
                    break
                duration += .35
    return None


def matching_velocity(route,now,measured,limits):
    """The new path must join at a reachable velocity, including on the move."""
    delay = max(0.,now-route.start)
    return math.dist(route.velocity_at(now),measured)<=min(limits)*min(.15,.075+delay)+1e-6
