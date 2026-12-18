import heapq
import math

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

# восстановление пути
def reconstruct(parent,state):
    path=[state]
    while state in parent:
        state=parent[state]; path.append(state)
    return path[::-1]

# классический алгоритм A*
def astar(grid,start,goal,max_expansions=200000):

    if not grid.free(start) or not grid.free(goal): 
        return []

    def h(p):
        return math.hypot(
            p[0]-goal[0],
            p[1]-goal[1]
        )*grid.res

    queue = [(h(start),0.,start)]; costs={start:0.}; parent={}; expanded=0

    while queue and expanded<max_expansions:
        _,g,current=heapq.heappop(queue)

        if g>costs[current]+1e-9: 
            continue

        if current==goal: 
            return reconstruct(parent,current)
        expanded+=1

        for nxt,length in grid.neighbours(current):
            ng=g+length

            if ng+1e-9<costs.get(nxt,float("inf")):
                costs[nxt]=ng; parent[nxt]=current
                heapq.heappush(queue,(ng+h(nxt),ng,nxt))
    return []

# движение препятствий
class Trajectory:

    def __init__(self,samples):
        self.samples=[tuple(map(float,s)) for s in samples]

        if len(self.samples)<2 or not all(math.isfinite(v) for s in self.samples for v in s):
            raise ValueError("at least two finite trajectory samples required")

        if any(b[0]<=a[0] for a,b in zip(self.samples,self.samples[1:])):
            raise ValueError("trajectory timestamps must strictly increase")

        self.start,self.end=self.samples[0][0],self.samples[-1][0]

#положение препятствия в заданное время
    def at(self,t):
        import bisect
        if t < self.start-1e-7 or t > self.end+1e-7: 
            raise ValueError("outside prediction coverage")

        i=min(max(0,bisect.bisect_right([s[0] for s in self.samples],t)-1),len(self.samples)-2)
        a,b=self.samples[i:i+2]; f=max(0.,min(1.,(t-a[0])/(b[0]-a[0])))
        return a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2])


#проверка столкновений
def segment_safe(a,b,t0,t1,trajectories,radius):

    if t1 < t0: return False
    for obj in trajectories:
        if t0 < obj.start-1e-7 or t1 > obj.end+1e-7: 
            return False
        cuts=[t0]+[s[0] for s in obj.samples if t0<s[0]<t1]+[t1]
        for u,v in zip(cuts,cuts[1:]):

            def relative(t):
                f=0. if t1==t0 else (t-t0)/(t1-t0)
                p=obj.at(t)
                return (
                    a[0]+f*(b[0]-a[0])-p[0],
                    a[1]+f*(b[1]-a[1])-p[1]
                )
                
            r0,r1=relative(u),relative(v)
            dx,dy=r1[0]-r0[0],r1[1]-r0[1]
            norm=dx*dx+dy*dy
            alpha=0. if norm==0 else max(0.,min(1.,-(r0[0]*dx+r0[1]*dy)/norm))

            if math.hypot(
                r0[0]+alpha*dx,
                r0[1]+alpha*dy
            )<=radius:
                return False
    return True

# def space_time_astar(grid,start,goal,trajectories,start_time,planning_time_step=.2,
#                      speed=.5,horizon=12.,dynamic_radius=.8,time_weight=.1,max_expansions=200000):

#     if not all(
#         math.isfinite(v) and v > 0
#         for v in (
#             planning_time_step,
#             speed,
#             horizon,
#             dynamic_radius,
#             time_weight
#         )
#     ):
#         raise ValueError(
#             "planning parameters must be finite and positive"
#         )

#     if not trajectories or not grid.free(start) or not grid.free(goal): 
#         return []

#     end = min(
#         start_time + horizon,
#         min(o.end for o in trajectories)
#     )

#     steps=int(math.floor(
#         (end-start_time)/planning_time_step+1e-8
#     ))

#     if steps < 0 or not segment_safe(
#         grid.world(start),
#         grid.world(start),
#         start_time,
#         start_time,
#         trajectories,
#         dynamic_radius
#     ):
#         return []

#     initial=(*start,0)
#     costs={initial:0.}
#     parent={}

# #эвристика
#     def heuristic(p):
#         d=math.hypot(
#             p[0]-goal[0],
#             p[1]-goal[1]
#         )*grid.res
#         return d+time_weight*d/speed

#     queue=[(heuristic(start),0.,initial)]; expanded=0

#     while queue and expanded<max_expansions:
#         _, g, current = heapq.heappop(queue)

#         if g>costs[current]+1e-9: 
#             continue

#         xy=current[:2]; 
#         k=current[2]; 
#         t0=start_time+k*planning_time_step

#     if xy == goal and segment_safe(
#         grid.world(xy),
#         grid.world(xy),
#         t0,
#         end,
#         trajectories,
#         dynamic_radius
#     ):
#         return reconstruct(parent,current)

#         expanded+=1

#         for nxt,length in list(grid.neighbours(xy))+[(xy,0.)]:

#             ticks = max(
#                 1,
#                 int(math.ceil(
#                     length/speed/planning_time_step-1e-9
#                 ))
#             )

#             nk = k+ticks

#             if nk > steps:
#                  continue

#             t1 = start_time+nk*planning_time_step

#             if not segment_safe(
#                 grid.world(xy),
#                 grid.world(nxt),
#                 t0,
#                 t1,
#                 trajectories,
#                 dynamic_radius
#             ):
#                 continue

#             state = (*nxt,nk); 
#             ng = g+length+time_weight*ticks*planning_time_step

#             if ng+1e-9 <costs.get(state,float('inf')):
#                 costs[state]=ng; parent[state]=current
#                 heapq.heappush(queue,(ng+heuristic(nxt),ng,state))
#     return []
def space_time_astar(
    grid, start, goal, trajectories,
    start_time, planning_time_step=.2,
    speed=.5, horizon=12., dynamic_radius=.8,
    time_weight=.1, max_expansions=200000,
    debug=False
):

    if not all(
        math.isfinite(v) and v > 0
        for v in (
            planning_time_step,
            speed,
            horizon,
            dynamic_radius,
            time_weight
        )
    ):
        raise ValueError(
            "planning parameters must be finite and positive"
        )

    if not trajectories or not grid.free(start) or not grid.free(goal):
        return []

    end = min(
        start_time + horizon,
        min(o.end for o in trajectories)
    )

    steps = int(math.floor(
        (end - start_time) / planning_time_step + 1e-8
    ))

    if steps < 0 or not segment_safe(
        grid.world(start),
        grid.world(start),
        start_time,
        start_time,
        trajectories,
        dynamic_radius
    ):
        return []

    initial = (*start, 0)
    costs = {initial: 0.}
    parent = {}

    # Эвристическая функция
    def heuristic(p):
        d = math.hypot(
            p[0] - goal[0],
            p[1] - goal[1]
        ) * grid.res

        return d + time_weight * d / speed

    queue = [(heuristic(start), 0., initial)]
    expanded = 0

    while queue and expanded < max_expansions:

        _, g, current = heapq.heappop(queue)

        if g > costs[current] + 1e-9:
            continue

        xy = current[:2]
        k = current[2]

        t0 = start_time + k * planning_time_step

        # Проверка достижения цели
        if xy == goal and segment_safe(
            grid.world(xy),
            grid.world(xy),
            t0,
            end,
            trajectories,
            dynamic_radius
        ):
            if debug:
                print(
                    '[STA*] SUCCESS:',
                    'expanded=', expanded,
                    'travel_time=', t0-start_time,
                    flush=True
                )
            return reconstruct(parent, current)

        expanded += 1

        # Перебор соседних клеток и ожидание
        for nxt, length in list(grid.neighbours(xy)) + [(xy, 0.)]:

            ticks = max(
                1,
                int(math.ceil(
                    length / speed / planning_time_step - 1e-9
                ))
            )

            nk = k + ticks

            if nk > steps:
                continue

            t1 = start_time + nk * planning_time_step

            # Проверка безопасности перехода
            if not segment_safe(
                grid.world(xy),
                grid.world(nxt),
                t0,
                t1,
                trajectories,
                dynamic_radius
            ):
                continue

            state = (*nxt, nk)

            ng = (
                g
                + length
                + time_weight * ticks * planning_time_step
            )

            if ng + 1e-9 < costs.get(state, float('inf')):

                costs[state] = ng
                parent[state] = current

                heapq.heappush(
                    queue,
                    (ng + heuristic(nxt), ng, state)
                )

    if debug:
        print(
            '[STA*] FAILED:',
            'expanded=', expanded,
            'queue=', len(queue),
            'limit=', max_expansions,
            'horizon=', end-start_time,
            flush=True
        )
    return []
