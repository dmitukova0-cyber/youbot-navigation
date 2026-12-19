"""Acceleration-limited straight motion primitives for the timed planner."""
from dataclasses import dataclass
from functools import lru_cache
import math

SAMPLE_STEP = .10


@dataclass(frozen=True)
class MotionProfile:
    length: float
    duration: float
    peak: float
    acceleration: float
    braking: float

    @classmethod
    @lru_cache(maxsize=256)
    def for_edge(cls,length,speed,acceleration,braking,step):
        k = 1./acceleration+1./braking
        peak = min(speed,math.sqrt(2.*length/k))
        duration = length/peak+.5*k*peak if peak else step
        duration = max(step,math.ceil(duration/step-1e-9)*step)
        return cls.for_duration(length,duration,acceleration,braking)

    @classmethod
    @lru_cache(maxsize=1024)
    def for_duration(cls,length,duration,acceleration,braking):
        k = 1./acceleration+1./braking
        discriminant = duration**2-2.*k*length
        if duration<=0. or discriminant < -1e-8:
            raise ValueError('distance cannot be traversed between stops in the scheduled time')
        peak = 2.*length/(duration+math.sqrt(max(0.,discriminant)))
        return cls(length,duration,peak,acceleration,braking)

    def velocity(self,t):
        return max(0.,min(self.acceleration*t,self.peak,self.braking*(self.duration-t)))

    def distance(self,t):
        ramp = self.peak/self.acceleration
        if t < ramp:
            return .5*self.acceleration*t*t
        if t >= self.duration-self.peak/self.braking:
            return self.length-.5*self.braking*(self.duration-t)**2
        return self.peak*(t-.5*ramp)

    def points(self,start,end):
        """Samples with a known chord-error bound, including ramp boundaries."""
        count = math.ceil(self.duration/SAMPLE_STEP)
        times = {i*self.duration/count for i in range(count+1)}
        times.update((self.peak/self.acceleration,self.duration-self.peak/self.braking))
        for t in sorted(times):
            fraction = self.distance(t)/self.length if self.length else 0.
            yield t,tuple(a+(b-a)*fraction for a,b in zip(start,end))

    @property
    def chord_error(self):
        return max(self.acceleration,self.braking)*SAMPLE_STEP**2/8.


class ProfiledPath(list):
    """Timed points plus velocities and admissible zero-speed handoff times."""

    def __init__(self,origin,motion_limits):
        super().__init__([origin])
        self.velocities = [(0.,0.)]
        self.stops = [origin[0]]
        self.motion_limits = motion_limits

    def append_motion(self,end,t):
        t0,*start = self[-1]
        profile = MotionProfile.for_duration(math.dist(start,end),t-t0,*self.motion_limits)
        direction = tuple((b-a)/profile.length if profile.length else 0.
                          for a,b in zip(start,end))
        for offset,point in profile.points(start,end):
            if t0+offset<=self[-1][0]+1e-9:
                continue
            self.append((t0+offset,*point))
            self.velocities.append(tuple(profile.velocity(offset)*v for v in direction))
        self[-1] = (t,*end)
        self.stops.append(t)

    def shifted(self,delta):
        result = ProfiledPath((self[0][0]+delta,*self[0][1:]),self.motion_limits)
        result.extend((t+delta,x,y) for t,x,y in self[1:])
        result.velocities = self.velocities.copy()
        result.stops = [t+delta for t in self.stops]
        return result


def cruise_profile(points,speed,limits,*,initial_velocity=(0.,0.)):
    """Blend velocity across travel edges and preserve explicit stationary waits."""
    from bisect import bisect_right

    path = ProfiledPath(points[0],limits)
    path.velocities[0] = initial_velocity
    if math.hypot(*initial_velocity)>1e-8:
        path.stops.clear()
    # The box filter's derivative is the difference of two velocity vectors
    # divided by its width. Even a reversal stays within the acceleration cap.
    width = 2.*speed/min(limits)
    leg = [tuple(points[0][1:])]

    def append_leg(waypoints,entry):
        t0,*origin = path[-1]
        history_start = tuple(p+.5*width*v for p,v in zip(origin,entry))
        positions = [history_start]
        times = [0.]
        integrals = [(0.,0.)]
        for target in waypoints[1:]:
            prev = positions[-1]
            duration = math.dist(prev,target)/speed
            if duration<=1e-9:
                continue
            positions.append(target)
            times.append(times[-1]+duration)
            integrals.append(tuple(i+.5*(a+b)*duration
                                   for i,a,b in zip(integrals[-1],prev,target)))
        if len(positions)==1:
            return

        def reference(t):
            if t<=0.:
                return (tuple(p+t*v for p,v in zip(history_start,entry)),
                        tuple(p*t+.5*v*t*t for p,v in zip(history_start,entry)))
            i = bisect_right(times,t)-1
            prev,tau = positions[i],t-times[i]
            if i+1<len(times):
                ratio = tau/(times[i+1]-times[i])
                point = tuple(a+(b-a)*ratio for a,b in zip(prev,positions[i+1]))
            else:
                point = prev
            return point,tuple(s+.5*(a+b)*tau for s,a,b in zip(integrals[i],prev,point))

        end = times[-1]+width
        count = math.ceil(end/SAMPLE_STEP)
        stamps = set(times) | {t+width for t in times} | {end*i/count for i in range(count+1)}
        for t in sorted(stamps):
            if t0+t<=path[-1][0]+1e-9:
                continue
            a,ia = reference(t-width)
            b,ib = reference(t)
            path.append((t0+t,*((v-u)/width for u,v in zip(ia,ib))))
            path.velocities.append(tuple((v-u)/width for u,v in zip(a,b)))
        path[-1] = (t0+end,*positions[-1])
        path.velocities[-1] = (0.,0.)
        path.stops.append(t0+end)

    entry = initial_velocity
    for previous,point in zip(points,points[1:]):
        if math.dist(previous[1:],point[1:])>1e-8:
            leg.append(tuple(point[1:]))
            continue
        if len(leg)>1:
            append_leg(leg,entry)
        path.append_motion(path[-1][1:],path[-1][0]+point[0]-previous[0])
        entry = (0.,0.)
        leg = [tuple(point[1:])]
    if len(leg)>1:
        append_leg(leg,entry)
    return path
