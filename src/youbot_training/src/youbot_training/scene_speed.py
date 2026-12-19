"""Deterministic acceleration-limited speed schedules for Gazebo fixtures."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SpeedMotion:
    name: str
    start: tuple
    heading: float
    distance: float
    delay: float
    max_speed: float
    phases: tuple

    def position(self,elapsed):
        t = max(0.,elapsed-self.delay)
        travelled = 0.
        for begin,end,x,v,a in self.phases:
            dt = min(t,end)-begin
            travelled = x+v*dt+.5*a*dt*dt
            if t<=end:
                break
        travelled = min(self.distance,travelled)
        return (self.start[0]+math.cos(self.heading)*travelled,
                self.start[1]+math.sin(self.heading)*travelled)


def speed_motion(name,settings,delay):
    """Compile timed target speeds and stops to continuous quadratic position."""
    unknown = settings.keys()-{'start','heading_deg','distance','speed','initial_speed',
                               'min_speed','max_speed','acceleration','deceleration','events'}
    if unknown:
        raise ValueError(f'{name}: unknown motion settings {sorted(unknown)}')
    start = tuple(settings['start'])
    heading = float(settings['heading_deg'])
    distance = float(settings['distance'])
    initial = float(settings.get('initial_speed',0.))
    target = float(settings['speed'])
    minimum = float(settings.get('min_speed',0.))
    maximum = float(settings.get('max_speed',max(initial,target)))
    accel = float(settings.get('acceleration',.18))
    brake = float(settings.get('deceleration',accel))
    values = (*start,heading,distance,initial,target,minimum,maximum,accel,brake)
    if (len(start)!=2 or not all(map(math.isfinite,values)) or min(distance,accel,brake)<=0
            or not 0.<=minimum<=maximum or maximum<=0. or not 0.<=initial<=maximum
            or not minimum<=target<=maximum or initial**2>2.*brake*distance):
        raise ValueError(f'{name}: invalid speed profile')
    events = settings.get('events',[])
    previous = -1.
    for event in events:
        t = float(event['at'])
        if set(event) not in ({'at','speed'},{'at','stop'}) or not math.isfinite(t) or t<0 or t<=previous:
            raise ValueError(f'{name}: invalid or unordered speed event')
        if 'speed' in event:
            v = float(event['speed'])
            if not math.isfinite(v) or not (v==0 or minimum<=v<=maximum):
                raise ValueError(f'{name}: event speed outside limits')
        elif not math.isfinite(float(event['stop'])) or float(event['stop'])<=0:
            raise ValueError(f'{name}: invalid stop duration')
        previous = t

    phases = []
    time,x,v = 0.,0.,initial
    finished = False

    def add(duration,slope):
        nonlocal time,x,v,finished
        if duration<=1e-10 or finished:
            return

        def endpoint(d):
            return x+v*d+.5*slope*d*d+(v+slope*d)**2/(2.*brake)

        if endpoint(duration)>=distance:
            lo,hi = 0.,duration
            for _ in range(48):
                mid = (lo+hi)/2.
                if endpoint(mid)<distance:
                    lo = mid
                else:
                    hi = mid
            duration = (lo+hi)/2.
            finished = True
        if duration>1e-10:
            phases.append((time,time+duration,x,v,slope))
            x += v*duration+.5*slope*duration*duration
            v = max(0.,v+slope*duration)
            time += duration
        if finished and v>1e-10:
            phases.append((time,time+v/brake,x,v,-brake))

    def advance(until,target_speed):
        slope = accel if target_speed>v else -brake
        add(min(until-time,abs(target_speed-v)/abs(slope)),slope)
        add(until-time,0.)

    for index,event in enumerate(events):
        t = float(event['at'])
        if t < time-1e-9 and not finished:
            raise ValueError(f'{name}: event overlaps a scheduled stop')
        advance(t,target)
        if finished:
            break
        if 'stop' in event:
            next_time = t+v/brake+float(event['stop'])
            if index+1<len(events) and float(events[index+1]['at'])<next_time-1e-9:
                raise ValueError(f'{name}: event overlaps a scheduled stop')
            advance(next_time,0.)
        else:
            target = float(event['speed'])
    if not finished and target>0.:
        advance(time+max(v,target)/min(accel,brake)+distance/target+1.,target)
    elif not finished and v>0.:
        advance(time+v/brake,0.)
    return SpeedMotion(name,start,math.radians(heading),distance,delay,maximum,tuple(phases))
