"""Geometry shared by Gazebo, occupancy, LiDAR filtering and prediction."""

from bisect import bisect_right
from dataclasses import dataclass
import json
import math
import random

from youbot_training.scene_speed import speed_motion

SCENES = ('original', 'near_wall', 'corridor', 'multi_static', 'two_dynamic',
          'multi_dynamic', 'complex', 'occlusion', 'replanning', 'head_on', 'multi_head_on',
          'overtaking', 'variable_speed', 'mixed_traffic', 'corridor_head_on',
          'sudden_crossing', 'sudden_multi_crossing', 'unexpected_turn')
OBJECT_SIDE = .4
COLORS = ((.86, .22, .20), (.15, .66, .32), (.83, .55, .10), (.55, .36, .86))


def rectangles(boxes):
    """Переводит центры и размеры физических блоков в границы."""
    return [(x-sx/2, y-sy/2, x+sx/2, y+sy/2) for x, y, sx, sy in boxes]


def point_clearance(point, box):
    """Евклидов зазор до прямоугольника, включая его углы."""
    x, y = point
    left, bottom, right, top = box
    return math.hypot(max(left-x, x-right, 0.), max(bottom-y, y-top, 0.))


def ray_box(origin, direction, box, padding=0.):
    """Первое пересечение луча с физическим блоком в метрах вдоль луча."""
    near, far = 0., math.inf
    for start, velocity, lo, hi in zip(origin, direction, box[:2], box[2:]):
        lo, hi = lo-padding, hi+padding
        if abs(velocity) < 1e-10:
            if not lo <= start <= hi:
                return math.inf
            continue
        a, b = (lo-start)/velocity, (hi-start)/velocity
        near, far = max(near, min(a,b)), min(far, max(a,b))
        if near > far:
            return math.inf
    return near


@dataclass(frozen=True)
class Motion:
    """Маршрут Gazebo с линейными участками и сглаженными углами."""
    name: str
    waypoints: tuple
    delay: float
    blend: float = .65

    def position(self, elapsed):
        t = elapsed-self.delay
        points = self.waypoints
        i = bisect_right(points, (t, math.inf, math.inf))
        if i == 0:
            return points[0][1:]
        if i == len(points):
            return points[-1][1:]

        def line(a, b, stamp):
            fraction = (stamp-a[0])/(b[0]-a[0])
            return (a[1]+fraction*(b[1]-a[1]), a[2]+fraction*(b[2]-a[2]))

        for corner in (i-1, i):
            if 0 < corner < len(points)-1:
                a, b, c = points[corner-1:corner+2]
                half = min(self.blend, (b[0]-a[0])/3, (c[0]-b[0])/3)
                # Явные остановки и стоянки сохраняют заданное положение.
                if (half and a[1:] != b[1:] and c[1:] != b[1:]
                        and abs(t-b[0]) < half):
                    left, right = b[0]-half, b[0]+half
                    fraction = (t-left)/(right-left)
                    start, end = line(a,b,left), line(b,c,right)
                    return tuple((1-fraction)**2*u+2*fraction*(1-fraction)*v+fraction**2*w
                                 for u,v,w in zip(start,b[1:],end))
        return line(points[i-1], points[i], t)


def read_scene(path, scene, overrides=None):
    """Читает и проверяет геометрию и независимые временные маршруты."""
    if scene not in SCENES:
        raise ValueError(f'unknown scene {scene}')
    with open(path, encoding='utf-8') as stream:
        config = json.load(stream)[scene]
    if not isinstance(overrides,(dict,type(None))):
        raise ValueError('object profiles must be a JSON object')
    overrides = overrides or {}
    if scene == 'original':
        if overrides:
            raise ValueError('object profiles require a configured scene')
        return config
    unknown = overrides.keys()-{item['name'] for item in config['objects']}
    if unknown:
        raise ValueError(f'unknown object names: {sorted(unknown)}')

    names = set()
    for box in config['boxes']:
        if len(box) != 4 or not all(map(math.isfinite, box)) or min(box[2:]) <= 0.:
            raise ValueError(f'{scene}: invalid static box')
    for item in config['objects']:
        if item['name'] in names:
            raise ValueError(f'{scene}: duplicate model name')
        names.add(item['name'])
        delay = item.get('delay',0.)
        if not math.isfinite(delay) or delay<0.:
            raise ValueError(f'{scene}: invalid delay for {item["name"]}')
        if item['name'] in overrides:
            override = overrides[item['name']]
            if not isinstance(override,dict):
                raise ValueError('per-object override must be a JSON object')
            item['motion'] = dict(item.get('motion',{}),**override)
        if 'motion' in item:
            speed_motion(item['name'],item['motion'],delay)
            continue
        points = item['waypoints']
        if (len(points) < 2 or any(len(p) != 3 or not all(map(math.isfinite,p)) for p in points)
                or points[0][0] != 0. or any(a[0] >= b[0] for a,b in zip(points,points[1:]))):
            raise ValueError(f'{scene}: invalid waypoints for {item["name"]}')
    return config


def scene_motions(config, seed):
    """Фиксирует воспроизводимое фазовое смещение в пределах 0,15 с."""
    rng = random.Random(seed)
    motions = []
    for item in config['objects']:
        delay = item.get('delay',0.)
        jitter = rng.uniform(0.,.15)
        if 'motion' in item and item['motion'].get('initial_speed',0.):
            if delay:
                raise ValueError('a delayed actor must start at zero speed')
        else:
            delay += jitter
        if 'motion' in item:
            motions.append(speed_motion(item['name'],item['motion'],delay))
        else:
            motions.append(Motion(item['name'],tuple(map(tuple,item['waypoints'])),delay))
    return motions


def disc_observed_clear(center, radius, origin, heading, angle_min, increment, ranges, range_max):
    """Проверяет, что лучи пересекают область от ближней до дальней границы."""
    dx,dy = center[0]-origin[0],center[1]-origin[1]
    distance = math.hypot(dx,dy)
    if distance <= radius or distance+radius > range_max:
        return False
    bearing = math.atan2(dy,dx)-heading
    sector = math.asin(radius/distance)
    count = 0
    for i, measured in enumerate(ranges):
        offset = (angle_min+i*increment-bearing+math.pi)%(2*math.pi)-math.pi
        if abs(offset) > sector:
            continue
        parallel = distance*math.cos(offset)
        cross = distance*math.sin(offset)
        far = parallel+math.sqrt(max(0.,radius*radius-cross*cross))
        if not measured > far+.03:
            return False
        count += 1
    return count >= 5 and count*increment >= 2*sector-2.5*increment
