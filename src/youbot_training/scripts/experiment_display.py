"""Publish common RViz display layers for single- and multi-object experiments."""

import math

from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker,MarkerArray

from youbot_training.scenes import COLORS


def force_markers(rospy,frame,stamp,forces,scale):
    markers = []
    for track_id,sample in forces.items():
        vectors = [('recovery',sample['recovery'],(.25,.55,1.)),
                   ('total',sample['total_after'],(1.,.85,.15))]
        vectors.extend((f"wall_{part['source']}",part['acceleration'],(1.,.35,.2))
                       for part in sample['repulsion'])
        x,y = sample['x'],sample['y']
        for name,(ax,ay),color in vectors:
            if math.hypot(ax,ay)<1e-8:
                continue
            arrow = Marker()
            arrow.header.frame_id = frame
            arrow.header.stamp = rospy.Time.from_sec(stamp)
            arrow.id,arrow.ns,arrow.type = track_id,name,Marker.ARROW
            arrow.pose.orientation.w = 1.
            z = .68 if name == 'total' else .57
            arrow.points = [Point(x,y,z),Point(x+scale*ax,y+scale*ay,z)]
            arrow.scale.x,arrow.scale.y,arrow.scale.z = .022,.048,.045
            arrow.color.r,arrow.color.g,arrow.color.b = color
            arrow.color.a = 1.
            arrow.lifetime = rospy.Duration(.5)
            markers.append(arrow)
    return MarkerArray(markers)


class ExperimentDisplay:
    """Рисует измерения, ID, оценки скорости и оба вида прогноза."""

    def __init__(self, rt):
        self.rt = rt
        self.objects = rt.rospy.Publisher('/experiment/object_tracks',MarkerArray,queue_size=1)
        self.forces = rt.rospy.Publisher('/experiment/potential_forces',MarkerArray,queue_size=1)
        self.nav = rt.rospy.Publisher('/experiment/navigation_marker',MarkerArray,queue_size=1)
        self.paths = {method:rt.rospy.Publisher('/experiment/'+method+'_tracks',MarkerArray,queue_size=1)
                      for method in ('kalman','potential')}

    def subscribed(self):
        """Избегает вычисления второго прогноза в ходовых испытаниях без RViz."""
        return any(pub.get_num_connections() for pub in (self.objects,self.forces,*self.paths.values()))

    def marker(self, stamp, namespace, index, marker_type, color):
        """Настраивает единый кадр, время и цвет слоя RViz."""
        msg = Marker()
        msg.header.frame_id = self.rt.a.frame
        msg.header.stamp = self.rt.rospy.Time.from_sec(stamp)
        msg.ns,msg.id,msg.type = namespace,index,marker_type
        msg.pose.orientation.w = 1.
        msg.color.r,msg.color.g,msg.color.b = color
        msg.color.a = 1.
        msg.lifetime = self.rt.rospy.Duration(1.)
        return msg

    def navigation(self,stamp,position,state,replans,method):
        if not self.nav.get_num_connections():
            return
        text = self.marker(stamp,'navigation',0,Marker.TEXT_VIEW_FACING,(.95,.95,.95))
        text.pose.position = Point(position[0],position[1]+.65,1.1)
        text.scale.z = .19
        text.text = f'{state} | {method} | replans {replans}'
        self.nav.publish(MarkerArray([text]))

    def delete_marker(self,stamp,namespace,index):
        marker = self.marker(stamp,namespace,index,Marker.POINTS,(0.,0.,0.))
        marker.action = Marker.DELETE
        return marker

    def publish(self, stamp, records, *, forces=None, removed=()):
        """Публикует слои в общем кадре и цветах стабильных ID."""
        markers = [self.delete_marker(stamp,namespace,key) for key in removed
                   for namespace in ('identity','estimate','velocity','protection','measurement')]
        forecasts = {method:[self.delete_marker(stamp,method,key) for key in removed]
                     for method in self.paths}
        for track_id,state,measurement,status,futures,uncertainty in records:
            color = COLORS[(track_id-1)%len(COLORS)]
            x,y,vx,vy = state
            label = self.marker(stamp,'identity',track_id,Marker.TEXT_VIEW_FACING,color)
            label.pose.position = Point(x,y+.28,.8)
            label.scale.z = .20
            label.text = f'#{track_id} {status}'
            estimate = self.marker(stamp,'estimate',track_id,Marker.CUBE,color)
            estimate.pose.position = Point(x,y,.25)
            estimate.scale.x = estimate.scale.y = .36
            estimate.scale.z = .1
            speed = self.marker(stamp,'velocity',track_id,Marker.ARROW,color)
            speed.points = [Point(x,y,.42),Point(x+vx,y+vy,.42)]
            speed.scale.x,speed.scale.y,speed.scale.z = .035,.075,.09
            protection = self.marker(stamp,'protection',track_id,Marker.LINE_STRIP,color)
            radius = self.rt.a.robot_radius+self.rt.a.max_error+self.rt.a.object_radius+uncertainty
            protection.scale.x = .024
            protection.color.a = .68
            protection.points = [Point(x+radius*math.cos(i*math.tau/40),
                                       y+radius*math.sin(i*math.tau/40),.09)
                                 for i in range(41)]
            markers.extend((label,estimate,speed,protection))
            if measurement is not None:
                marker = self.marker(stamp,'measurement',track_id,Marker.SPHERE,color)
                marker.pose.position = Point(*measurement,.12)
                marker.scale.x = marker.scale.y = marker.scale.z = .14
                markers.append(marker)
            for method,samples in futures.items():
                line_color = tuple(.45+.55*channel for channel in color) if method == 'kalman' else color
                line = self.marker(stamp,method,track_id,Marker.LINE_STRIP,line_color)
                line.scale.x = .020 if method == 'kalman' else .05
                z = .48 if method == 'kalman' else .35
                line.points = [Point(px,py,z) for _,px,py in samples]
                forecasts[method].append(line)
        for label,position,color in (('start',self.rt.a.start,(.2,.9,.2)),
                                     ('goal',self.rt.a.goal,(.1,.7,.95))):
            marker = self.marker(stamp,label,0,Marker.CYLINDER,color)
            marker.pose.position = Point(*position,.04)
            marker.scale.x = marker.scale.y = .25
            marker.scale.z = .08
            markers.append(marker)
        if (forces or removed) and self.forces.get_num_connections():
            arrows = force_markers(self.rt.rospy,self.rt.a.frame,stamp,forces or {},self.rt.a.force_scale)
            if removed:
                # The force namespaces vary with each forecast's interactions.
                clear = self.delete_marker(stamp,'',0)
                clear.action = Marker.DELETEALL
                arrows.markers.insert(0,clear)
            self.forces.publish(arrows)
        self.objects.publish(MarkerArray(markers))
        for method,items in forecasts.items():
            self.paths[method].publish(MarkerArray(items))
