from bisect import bisect_left, bisect_right
import heapq
import math

from youbot_training.motion_profile import MotionProfile, ProfiledPath, SAMPLE_STEP

class Grid:
    def __init__(
        self,
        width,             # Количество клеток по ширине
        height,            # Количество клеток по высоте
        resolution,        # Размер клетки в метрах
        data,              # Массив значений занятости клеток
        origin=(0.,0.),    # Начало координат карты
        yaw=0.,            # Угол поворота карты относительно мировой системы координат
        robot_radius=.35   # Эффективный радиус робота в метрах
        ):

        if width<=0 or height<=0 or len(data)!=width*height or not math.isfinite(resolution) or resolution<=0:
            raise ValueError("invalid grid")

        if not all(math.isfinite(v) for v in (*origin,yaw,robot_radius)) or robot_radius<0:
            raise ValueError("invalid map geometry")

        self.width, self.height, self.res=width,height, resolution
        self.origin, self.yaw=origin, yaw
        self.blocked = set()

        reach=int(math.ceil(robot_radius/resolution + 0.5)) # Расширение препятствий на радиус робота

        for y in range(height):
            for x in range(width):

                if data[y*width+x]<0 or data[y*width+x]>=50:

                    for dy in range(-reach,reach+1):
                        for dx in range(-reach,reach+1):

                            # перебираем окр. клетки и вычисляем расстояние
                            if math.hypot(
                                max(abs(dx)-.5,0),
                                max(abs(dy)-.5,0)
                                )*resolution <= robot_radius+1e-9:
                                self.blocked.add((x+dx,y+dy))

        # Защита от границ карты
        for y in range(height):
            for x in range(width):

                if min(x+.5,y+.5,width-x-.5,height-y-.5)*resolution<robot_radius:
                    self.blocked.add((x,y))

    # перевод координат в клетку
    def cell(self,x,y):
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        dx,dy=x-self.origin[0],y-self.origin[1]
        return math.floor((c*dx+s*dy)/self.res),math.floor((-s*dx+c*dy)/self.res)

    # обратное преобразование
    def world(self,cell):
        x,y=(cell[0]+.5)*self.res,(cell[1]+.5)*self.res
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        return self.origin[0]+c*x-s*y,self.origin[1]+s*x+c*y

    # проверка проходимости
    def free(self,cell):
        x,y=cell
        return 0<=x<self.width and 0<=y<self.height and cell not in self.blocked

    # поиск соседних клеток
    def neighbours(self,cell):
        x,y=cell
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
            nxt = x+dx,y+dy
            if self.free(nxt) and (not(dx and dy) or (self.free((x+dx,y)) and self.free((x,y+dy)))):
                yield nxt,math.hypot(dx,dy)*self.res # yield возвращает значения по одному

def grid_segment_free(grid, start, end):
    """Check the inflated grid along a continuous segment, including diagonals."""
    previous = grid.cell(*start)
    if not grid.free(previous):
        return False
    count = max(1, math.ceil(math.dist(start,end)/(grid.res*.1)))
    for index in range(1,count+1):
        fraction = index/count
        cell = grid.cell(*(a+(b-a)*fraction for a,b in zip(start,end)))
        if not grid.free(cell):
            return False
        if cell[0] != previous[0] and cell[1] != previous[1]:
            if not (grid.free((cell[0],previous[1])) and grid.free((previous[0],cell[1]))):
                return False
        previous = cell
    return True


# The virtual entrance allows waiting or moving directly from the measured pose.
EXACT_START = (-1,-1)


# восстановление пути
def reconstruct(parent,state):
    path=[state]
    while state in parent:
        state=parent[state]; path.append(state)
    return path[::-1]

# классический алгоритм A*
def astar(grid,start,goal,max_expansions=200000,*,stats=None,expanded_nodes=None):

    expanded = 0

    def result(reason, path):
        if stats is not None:
            stats.update(reason=reason,expanded=expanded)
        return path

    if not grid.free(start) or not grid.free(goal):
        return result('blocked_endpoint',[])

    def h(p):
        return math.hypot(
            p[0]-goal[0],
            p[1]-goal[1]
        )*grid.res

    queue = [(h(start),0.,start)]; costs={start:0.}; parent={}

    while queue and expanded<max_expansions:
        _,g,current=heapq.heappop(queue)

        if g>costs[current]+1e-9: 
            continue

        if current==goal: 
            return result('success',reconstruct(parent,current))
        expanded+=1
        if expanded_nodes is not None:
            expanded_nodes.append((current,g))

        for nxt,length in grid.neighbours(current):
            ng=g+length

            if ng+1e-9<costs.get(nxt,float("inf")):
                costs[nxt]=ng; parent[nxt]=current
                heapq.heappush(queue,(ng+h(nxt),ng,nxt))
    return result('expansion_limit' if queue else 'frontier_exhausted',[])

# движение препятствий
class Trajectory:

    def __init__(self,samples, *, margin=0., departure_margin=None):
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("trajectory safety margin must be finite and nonnegative")
        if departure_margin is not None and not 0.<=departure_margin<=margin:
            raise ValueError("invalid departure clearance")
        self.margin = margin
        self.departure_margin = departure_margin
        self.samples = samples if isinstance(samples,ProfiledPath) else [tuple(map(float,s)) for s in samples]
        self.stops = getattr(samples,'stops',())
        self.chord_error = max(samples.motion_limits)*SAMPLE_STEP**2/8. if self.stops else 0.

        if len(self.samples)<2 or not all(math.isfinite(v) for s in self.samples for v in s):
            raise ValueError("at least two finite trajectory samples required")

        if any(b[0]<=a[0] for a,b in zip(self.samples,self.samples[1:])):
            raise ValueError("trajectory timestamps must strictly increase")

        self.start,self.end=self.samples[0][0],self.samples[-1][0]

#положение препятствия в заданное время
    def at(self,t):
        if t < self.start-1e-7 or t > self.end+1e-7: 
            raise ValueError("outside prediction coverage")

        # Координаты конечны, поэтому (t, inf) лежит после образца с меткой t.
        i=min(max(0,bisect_right(self.samples,(t,math.inf))-1),len(self.samples)-2)
        a,b=self.samples[i:i+2]; f=max(0.,min(1.,(t-a[0])/(b[0]-a[0])))
        return a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2])


    def waiting_at(self,t):
        i = min(max(0,bisect_right(self.samples,(t,math.inf))-1),len(self.samples)-2)
        return self.samples[i][1:]==self.samples[i+1][1:]

    def velocity_at(self,t):
        i = min(max(0,bisect_right(self.samples,(t,math.inf))-1),len(self.samples)-2)
        a,b = self.samples[i:i+2]
        dt = b[0]-a[0]
        if not self.stops:
            return tuple((y-x)/dt for x,y in zip(a[1:],b[1:]))
        fraction = max(0.,min(1.,(t-a[0])/dt))
        return tuple(v+fraction*(w-v) for v,w in zip(self.samples.velocities[i],
                                                    self.samples.velocities[i+1]))


def motion_segment_safe(a,b,t0,t1,obstacles,radius,limits):
    if not obstacles:
        return True
    profile = MotionProfile.for_duration(math.dist(a,b),t1-t0,*limits)
    average = profile.length/profile.duration
    before = average/profile.acceleration
    after = profile.duration-average/profile.braking
    departure = max(abs(profile.distance(t)-average*t) for t in (before,after))
    if segment_safe(a,b,t0,t1,obstacles,radius+departure):
        return True
    points = list(profile.points(a,b))
    return all(segment_safe(p,q,t0+x,t0+y,obstacles,radius+profile.chord_error)
               for (x,p),(y,q) in zip(points,points[1:]))


def _motion_edges(grid,cell,excluded):
    for neighbour,length in grid.neighbours(cell):
        dx,dy = neighbour[0]-cell[0],neighbour[1]-cell[1]
        previous = cell
        for count in range(1,5):
            nxt = cell[0]+count*dx,cell[1]+count*dy
            if (not grid.free(nxt) or nxt in excluded
                    or (dx and dy and any(not grid.free(c) or c in excluded for c in
                        ((previous[0]+dx,previous[1]),(previous[0],previous[1]+dy))))):
                break
            if count in (1,2,4):
                yield nxt,length*count
            previous = nxt


def _edge_ticks(length,step,speeds,limits):
    if limits:
        return sorted({round(MotionProfile.for_edge(round(length,10),v,*limits,step).duration/step)
                       for v in speeds})
    return sorted({max(1,math.ceil(length/v/step-1e-9)) for v in speeds})


#проверка столкновений
def segment_safe(a,b,t0,t1,trajectories,radius):

    if t1 < t0: return False
    for obj in trajectories:
        expanded_radius = radius+obj.margin
        if t0 < obj.start-1e-7 or t1 > obj.end+1e-7: 
            return False
        left = bisect_right(obj.samples, (t0, math.inf))
        right = bisect_left(obj.samples, (t1,))
        duration = t1-t0
        avx, avy = b[0]-a[0], b[1]-a[1]
        ox, oy = obj.at(t0)
        rx, ry = a[0]-ox, a[1]-oy
        for v, ox, oy in (*obj.samples[left:right], (t1, *obj.at(t1))):
            fraction = (v-t0)/duration if duration else 0.
            nx, ny = a[0]+fraction*avx-ox, a[1]+fraction*avy-oy
            dx, dy = nx-rx, ny-ry
            norm = dx*dx+dy*dy
            alpha = max(0., min(1., -(rx*dx+ry*dy)/norm)) if norm else 0.
            closest = math.hypot(rx+alpha*dx,ry+alpha*dy)
            if closest<=expanded_radius:
                initial = math.hypot(rx,ry)
                # A certified departure can leave growing uncertainty, but
                # cannot move closer inside it or enter it from outside.
                if (obj.departure_margin is None or initial>expanded_radius
                        or closest<=radius+obj.departure_margin or closest<initial-1e-8):
                    return False
            rx, ry = nx, ny
    return True

def _static_cost_to_goal(grid, goal, step, speed, time_weight, cancelled, excluded=(), speeds=None, motion_limits=None):
    """Точная нижняя оценка стоимости на статической решётке и данные её рёбер."""
    speeds = tuple(speeds or (speed,))
    neighbours = {}
    positions = {}
    costs = {goal: 0.}
    queue = [(0., goal)]
    while queue:
        cost, cell = heapq.heappop(queue)
        if cost > costs[cell]:
            continue
        if cancelled is not None and len(neighbours)%32 == 0 and cancelled():
            return None
        positions[cell] = grid.world(cell)
        edges = []
        candidates = _motion_edges(grid,cell,excluded) if motion_limits else grid.neighbours(cell)
        for nxt,length in candidates:
            if nxt in excluded:
                continue
            if not motion_limits and (nxt[0] != cell[0] and nxt[1] != cell[1]
                    and ((nxt[0],cell[1]) in excluded or (cell[0],nxt[1]) in excluded)):
                continue
            durations = _edge_ticks(length,step,speeds,motion_limits)
            for ticks in durations:
                edges.append((nxt,ticks,length+time_weight*ticks*step))
            lower_time = length/max(speeds) if motion_limits else durations[0]*step
            candidate = cost + length + time_weight*lower_time
            if candidate < costs.get(nxt, math.inf):
                costs[nxt] = candidate
                heapq.heappush(queue, (candidate, nxt))
        edges.append((cell, 1, time_weight*step))
        neighbours[cell] = edges
    return costs, neighbours, positions


def _cached_static(grid,goal,step,speed,time_weight,interrupt,speeds,limits):
    key = (goal,step,speed,time_weight,speeds,limits,frozenset(grid.blocked))
    entry = getattr(grid,'_space_time_static',None)
    if entry is not None and entry[0]==key:
        return entry[1]
    result = _static_cost_to_goal(grid,goal,step,speed,time_weight,interrupt,
                                 speeds=speeds,motion_limits=limits)
    if result is not None:
        grid._space_time_static = key,result
    return result


def _terminal_cost(grid,goal,excluded,speed,time_weight,interrupt):
    """Distance-only graph costs for ranking partial paths around terminal occupancy."""
    costs = {goal:0.}
    queue = [(0.,goal)]
    while queue:
        if interrupt():
            return {}
        cost,cell = heapq.heappop(queue)
        if cost>costs[cell]:
            continue
        for nxt,length in grid.neighbours(cell):
            if (nxt in excluded or (nxt[0]!=cell[0] and nxt[1]!=cell[1]
                    and ((nxt[0],cell[1]) in excluded or (cell[0],nxt[1]) in excluded))):
                continue
            candidate = cost+length*(1.+time_weight/speed)
            if candidate<costs.get(nxt,math.inf):
                costs[nxt] = candidate
                heapq.heappush(queue,(candidate,nxt))
    return costs


def space_time_astar(
    grid, start, goal, trajectories,
    start_time, planning_time_step=.2,
    speed=.5, horizon=12., dynamic_radius=.8,
    time_weight=.1, max_expansions=200000,
    debug=False, *, stats=None, cancelled=None, allow_partial=False,
    start_position=None, speeds=None, motion_limits=None, budget_expired=None
):
    """Планирует по статической решётке с непрерывной проверкой движения объектов."""
    step = planning_time_step
    if not all(math.isfinite(v) and v > 0
               for v in (step, speed, horizon, dynamic_radius, time_weight)):
        raise ValueError("planning parameters must be finite and positive")

    speeds = tuple(speeds or (speed,))
    if any(not math.isfinite(v) or v <= 0 for v in speeds):
        raise ValueError("Invalid speed options")

    if motion_limits and (len(motion_limits)!=2 or not all(math.isfinite(v) and v>0 for v in motion_limits)):
        raise ValueError("Invalid motion limits")

    expanded = 0

    def result(reason, path=None):
        if stats is not None:
            stats.update(reason=reason, expanded=expanded)
        if debug:
            status = 'SUCCESS' if path else 'FAILED'
            travel = path[-1][2]*step if path else None
            print(f'[STA*] {status}: reason={reason} expanded={expanded} '
                  f'limit={max_expansions} travel_time={travel}', flush=True)
        return path or []

    def hard_cancel():
        return cancelled is not None and cancelled()

    def out_of_budget():
        return budget_expired is not None and budget_expired()

    def interrupt():
        return hard_cancel() or out_of_budget()

    if interrupt():
        return result('cancelled' if hard_cancel() else 'budget_exhausted')
    if not grid.free(start) or not grid.free(goal):
        return result('blocked_static_endpoint')

    end = min(start_time+horizon, min((o.end for o in trajectories), default=math.inf))
    steps = math.floor((end-start_time)/step+1e-8)
    if steps < 0 or any(start_time < o.start-1e-7 for o in trajectories):
        return result('prediction_coverage')
    goal_position = grid.world(goal)
    entrance = start if start_position is None else EXACT_START
    start_position = grid.world(start) if start_position is None else tuple(start_position)
    if not segment_safe(start_position, start_position, start_time, start_time,
                        trajectories, dynamic_radius):
        return result('blocked_start')
    if not allow_partial and not segment_safe(goal_position, goal_position, end, end,
                                              trajectories, dynamic_radius):
        return result('blocked_goal_at_horizon')

    if max_expansions <= 0:
        return result('expansion_limit')
    static = _cached_static(grid,goal,step,speed,time_weight,interrupt,speeds,motion_limits)
    if static is None:
        return result('cancelled' if hard_cancel() else 'budget_exhausted')
    heuristic,neighbours,positions = static
    if start not in heuristic:
        return result('static_disconnected')
    if entrance == EXACT_START:
        # Cached map data is immutable to each request; the entrance is local.
        heuristic,neighbours,positions = heuristic.copy(),neighbours.copy(),positions.copy()
        positions[entrance] = start_position
        edges = []
        entries = _motion_edges(grid,start,()) if motion_limits else grid.neighbours(start)
        for nxt in [start, *(cell for cell,_ in entries)]:
            if nxt not in positions or not grid_segment_free(grid,start_position,positions[nxt]):
                continue
            length = math.dist(start_position,positions[nxt])
            for ticks in _edge_ticks(length,step,speeds,motion_limits):
                edges.append((nxt,ticks,length+time_weight*ticks*step))
        if not edges:
            return result('blocked_static_entrance')
        heuristic[entrance] = min(weight+heuristic[nxt] for nxt,_,weight in edges)
        neighbours[entrance] = edges+[(entrance,1,time_weight*step)]

    continuation = {}
    if allow_partial and trajectories:
        centers = [(obj.at(end),dynamic_radius+obj.margin) for obj in trajectories]
        excluded = {cell for cell,point in positions.items()
                    if any(math.dist(point,center) <= radius for center,radius in centers)}
        if goal not in excluded:
            continuation = _terminal_cost(grid,goal,excluded,max(speeds),time_weight,interrupt)

    initial = (*entrance, 0)
    costs = {initial: 0.}
    parent = {}
    queue = [(heuristic[entrance], 0, 0., initial)]
    partial = None
    partial_rank = (math.inf,math.inf,math.inf)

    while queue and expanded < max_expansions:
        if hard_cancel():
            return result('cancelled')
        if out_of_budget():
            if partial is not None:
                return result('partial_budget',reconstruct(parent,partial))
            return result('budget_exhausted')
        _, _, g, current = heapq.heappop(queue)
        if g > costs[current] + 1e-9:
            continue
        xy, k = current[:2], current[2]
        t0 = start_time+k*step
        if xy == goal and segment_safe(goal_position, goal_position, t0, end,
                                       trajectories, dynamic_radius):
            return result('success', reconstruct(parent, current))

        if allow_partial and xy != entrance and math.dist(positions[xy],start_position) > .1:
            # Compare a complete local decision, including the cost of holding
            # this endpoint through the verified prediction interval.
            estimate = continuation.get(xy,heuristic[xy]+(2*dynamic_radius if continuation else 0.))
            rank = (round(g+estimate+time_weight*(end-t0),8),estimate,-k)
            if rank < partial_rank and segment_safe(positions[xy],positions[xy],t0,end,
                                                   trajectories,dynamic_radius):
                partial,partial_rank = current,rank

        expanded += 1
        for nxt, ticks, weight in neighbours[xy]:
            if interrupt():
                break
            nk = k+ticks
            if nk > steps:
                continue
            state = (*nxt, nk)
            ng = g + weight
            if ng + 1e-9 >= costs.get(state, math.inf):
                continue
            collision_check = motion_segment_safe if motion_limits and xy!=nxt else segment_safe
            arguments = (positions[xy],positions[nxt],t0,start_time+nk*step,trajectories,dynamic_radius)
            if not collision_check(*arguments,*((motion_limits,) if collision_check is motion_segment_safe else ())):
                continue
            costs[state] = ng
            parent[state] = current
            # При равной нижней оценке сначала проверяется путь, ближе дошедший до цели.
            heapq.heappush(queue, (ng+heuristic[nxt], -nk, ng, state))

    if partial is not None:
        return result('partial',reconstruct(parent,partial))
    return result('expansion_limit' if queue else 'frontier_exhausted')
