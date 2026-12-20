from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import rospy
from visualization_msgs.msg import Marker

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from experiment_4_astar_kalman import Navigation
from experiment_display import ExperimentDisplay
from experiment_multi_tracking import MultiTracking
from youbot_training.planning import Grid, Trajectory


class TrackExpiryTests(unittest.TestCase):
    def set_up_tracking(self,method='kalman'):
        rt = Mock()
        rt.a = SimpleNamespace(process_noise=.1,noise_std=.05,max_measurement_gap=1.,
                               number=4,obstacle=(3.,1.,.4,.4),horizon=8.,lead=2.,
                               prediction_method=method,preferred_velocity='mean',
                               object_radius=.3,robot_radius=.4,max_error=.15,frame='odom',timeout=.5)
        rt.tracking_updates = 0
        tracking = MultiTracking(rt)
        for i in range(8):
            self.frame(tracking,1.+i*.125,((1.3-i*.03,0.),))
        self.assertTrue(tracking.manager.tracks[1].confirmed)
        return tracking

    @staticmethod
    def frame(tracking,stamp,points):
        msg = SimpleNamespace(header=SimpleNamespace(stamp=rospy.Time.from_sec(stamp),frame_id='odom'),
                              poses=[SimpleNamespace(position=SimpleNamespace(x=x,y=y)) for x,y in points])
        tracking.receive(msg)
        return tracking.update(stamp)

    def test_expiry_after_tracking_window_for_both_predictions(self):
        for method in ('kalman','potential'):
            with self.subTest(method=method):
                tracking = self.set_up_tracking(method)
                old = tracking.manager.tracks[1]
                tracking.force_samples[1] = {}
                self.frame(tracking,2.375,())
                self.assertEqual(tracking.by_id(11.)[1].margin,0.)
                self.assertTrue(self.frame(tracking,2.376,()))
                self.assertFalse(tracking.by_id(11.))
                self.assertNotIn(1,tracking.cache)
                self.assertNotIn(1,tracking.force_samples)
                self.assertIn('LOST',tracking.track_transitions[1])
                self.assertEqual(old.stamp,1.875)
                self.assertTrue(any(c.args==('track_status',) and c.kwargs['status']=='LOST'
                                    and c.kwargs['reason']=='measurement_expired'
                                    for c in tracking.rt.log.row.call_args_list))
                tracking.rt.publish_path.assert_called_with('prediction',[])
                self.assertEqual(tracking.rt.track_display.publish.call_args.kwargs['removed'],{1})

    def test_detection_after_gap_gets_new_id_even_without_intermediate_frame(self):
        tracking = self.set_up_tracking()
        point = tracking.manager.tracks[1].measurement
        self.frame(tracking,2.376,(point,))
        self.assertEqual(set(tracking.by_id(11.)),{2})

    def test_detector_timeout_still_expires_tracks(self):
        tracking = self.set_up_tracking()
        self.assertFalse(tracking.update(2.376))
        self.assertEqual(tracking.input_issue,'detection_stale')
        self.assertFalse(tracking.by_id(11.))

    def test_navigation_consumes_only_current_ids(self):
        nav = Navigation.__new__(Navigation)
        nav.last_forecasts,nav.last_measurements,nav.last_velocities = ({1:'old',2:'keep'},
                                                                      {1:1.,2:2.},{1:(),2:()})
        nav.tracking = SimpleNamespace(manager=SimpleNamespace(tracks={2:object()}))
        nav.search = SimpleNamespace(track_ids=(1,),stop=Mock())
        search = nav.search
        nav.reject = Mock()
        nav.prune_forecasts(2.5)
        for history in (nav.last_forecasts,nav.last_measurements,nav.last_velocities):
            self.assertEqual(set(history),{2})
        search.stop.set.assert_called_once_with()
        nav.reject.assert_called_once_with(2.5,'track_expired')

    def test_step_follows_route_after_expiry_but_stops_for_raw_lidar(self):
        for points,expected in (((),'TRACK_ROUTE'),(((.45,0.),),'LIDAR_HOLD')):
            with self.subTest(state=expected):
                tracking = self.set_up_tracking()
                now = 2.376
                self.frame(tracking,now,())
                nav = Navigation.__new__(Navigation)
                nav.tracking,nav.rt,nav.a = tracking,tracking.rt,tracking.rt.a
                nav.rt.grid = Grid(20,20,.2,[0]*400,(-2.,-2.),robot_radius=0.)
                nav.a.goal,nav.a.start = (.65,0.),(0.,0.)
                nav.a.max_speed,nav.a.adaptive_speed = .2,False
                nav.initial = nav.active = Trajectory([(now,0.,0.),(7.,*nav.a.goal)])
                nav.started,nav.actor_started = now,True
                nav.search = SimpleNamespace(track_ids=(),moving_handoff=True,start=now+1.)
                nav.previous_stamp = None
                nav.handoff_lookahead,nav.traversal_limit,nav.radius = 3.,.65,.85
                nav.last_forecasts,nav.last_measurements,nav.last_velocities = {1:None},{1:1.875},{1:()}
                nav.map_ready,nav.collect,nav.request,nav.report = (Mock(return_value=True),Mock(),Mock(),Mock())
                nav.scan,nav.accepted_scan,nav.buffer,nav.boxes = None,None,None,()
                twist = SimpleNamespace(linear=SimpleNamespace(x=0.,y=0.))
                with patch('experiment_4_astar_kalman.scan_obstacles',return_value=(points,None)):
                    nav.step((now,0.,0.,0.,twist))
                self.assertEqual(nav.report.call_args.args[0],expected)
                self.assertEqual(nav.collect.call_args.args[2],{})
                self.assertTrue(nav.diagnostics['hold_safe'])
                nav.request.assert_not_called()

    def test_expired_markers_are_deleted_immediately(self):
        rt = Mock()
        rt.a.start,rt.a.goal,rt.a.frame = (0.,0.),(1.,0.),'odom'
        rt.rospy.Time,rt.rospy.Duration = rospy.Time,rospy.Duration
        rt.rospy.Publisher.side_effect = [Mock() for _ in range(5)]
        display = ExperimentDisplay(rt)
        display.publish(3.,[],removed={7})
        objects = display.objects.publish.call_args.args[0].markers
        self.assertEqual(len([m for m in objects if m.id==7 and m.action==Marker.DELETE]),5)
        for method,pub in display.paths.items():
            marker, = pub.publish.call_args.args[0].markers
            self.assertEqual((marker.ns,marker.id,marker.action),(method,7,Marker.DELETE))
        self.assertEqual(display.forces.publish.call_args.args[0].markers[0].action,Marker.DELETEALL)


if __name__ == '__main__':
    unittest.main()
