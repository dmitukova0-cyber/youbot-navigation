"""Gazebo-only ground-truth clearance and contact recorder."""

from collections import deque
import math
from threading import Lock

from youbot_training.scenes import point_clearance, rectangles


class GazeboAudit:
    """Сохраняет независимые показания симулятора только для оценки результатов."""

    def __init__(self, ros, args, log, boxes):
        from gazebo_msgs.msg import ContactsState, ModelStates
        from geometry_msgs.msg import PointStamped
        from visualization_msgs.msg import MarkerArray

        self.ros,self.log = ros,log
        self.frame = args.frame
        self.boxes = rectangles(boxes)
        self.names = ([model['name'] for model in args.scene_config['objects']]
                      if args.scene != 'original' else ['experiment_person'])
        self.static_limit = args.robot_radius+args.max_error
        self.dynamic_limit = self.static_limit+args.object_radius
        self.lock = Lock()
        self.active = True
        self.max_gap = 0.
        self.last = None
        self.samples = 0
        self.minimum_static = None
        self.minimum_dynamic = {}
        self.static_violations = 0
        self.dynamic_violations = {name:0 for name in self.names}
        self.contact_frames = 0
        self.contacts = 0
        self.messages = deque()
        self.truth = ros.Publisher('/experiment/truth',PointStamped,queue_size=5)
        self.truth_tracks = ros.Publisher('/experiment/truth_tracks',MarkerArray,queue_size=5)
        self.subs = [
            ros.Subscriber('/experiment/audit_model_states',ModelStates,self.states,queue_size=1),
            ros.Subscriber('/experiment/contacts',ContactsState,self.contact,queue_size=30),
        ]

    def states(self, message):
        """Сохраняет состояние всех моделей одного такта вместе с его ROS-временем."""
        stamp = self.ros.Time.now().to_sec()
        with self.lock:
            if self.active:
                self.observe(stamp,message)

    def contact(self, message):
        """Регистрирует контакты физических коллизий, опубликованные датчиком Gazebo."""
        with self.lock:
            if not self.active:
                return
            self.contact_frames += 1
            for item in message.states:
                pairs = item.collision1_name,item.collision2_name
                if any(part.split('::',1)[0].strip('/') == 'youbot' for part in pairs):
                    self.messages.append((message.header.stamp.to_sec(),*pairs))

    def observe(self, stamp, message):
        """Вычисляет дистанции независимо от состояния цикла управления."""
        self.flush_contacts()
        if stamp <= 0. or (self.last is not None and stamp <= self.last):
            return
        from geometry_msgs.msg import PointStamped
        from visualization_msgs.msg import Marker,MarkerArray
        poses = {name.strip('/'):pose for name,pose in zip(message.name,message.pose)}
        if 'youbot' not in poses:
            return
        robot = poses['youbot'].position
        markers = []
        when = self.ros.Time.from_sec(stamp)
        if self.last is not None:
            self.max_gap = max(self.max_gap,stamp-self.last)
        self.last = stamp
        self.samples += 1
        position = robot.x,robot.y
        self.log.row('robot_gazebo',time=stamp,x=robot.x,y=robot.y)
        if self.boxes:
            distance = min(point_clearance(position,box) for box in self.boxes)
            self.minimum_static = distance if self.minimum_static is None else min(distance,self.minimum_static)
            violation = distance < self.static_limit
            self.static_violations += violation
            self.log.row('static_clearance',time=stamp,meters=distance,violation=violation)
        for i,name in enumerate(self.names):
            pose = poses.get(name)
            if pose is None:
                continue
            obj = pose.position
            marker = Marker()
            marker.header.frame_id,marker.header.stamp = self.frame,when
            marker.id,marker.ns,marker.pose = i,name,pose
            markers.append(marker)
            if name == 'experiment_person':
                point = PointStamped()
                point.header.frame_id,point.header.stamp,point.point = self.frame,when,obj
                self.truth.publish(point)
            distance = math.hypot(robot.x-obj.x,robot.y-obj.y)
            self.minimum_dynamic[name] = min(distance,self.minimum_dynamic.get(name,math.inf))
            violation = distance < self.dynamic_limit
            self.dynamic_violations[name] += violation
            self.log.row('truth_objects',time=stamp,object_id=name,x=obj.x,y=obj.y,
                         robot_distance=distance,violation=violation)
        if markers:
            self.truth_tracks.publish(MarkerArray(markers))

    def flush_contacts(self):
        """Сохраняет полученные контакты до закрытия файлов."""
        while self.messages:
            stamp,a,b = self.messages.popleft()
            self.contacts += 1
            self.log.row('contacts',time=stamp,collision_a=a,collision_b=b)

    def summary(self):
        """Возвращает только измеренные минимумы и диагностические счётчики."""
        with self.lock:
            self.active = False
            self.flush_contacts()
        for sub in self.subs:
            sub.unregister()
        return dict(audit_samples=self.samples,audit_max_gap=self.max_gap,
                    min_static_clearance=self.minimum_static,
                    min_truth_distance_by_object=self.minimum_dynamic,
                    static_clearance_violations=self.static_violations,
                    dynamic_clearance_violations=self.dynamic_violations,
                    gazebo_contact_samples=self.contacts,contact_sensor_frames=self.contact_frames)
