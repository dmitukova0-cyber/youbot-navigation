import math
import unittest

from youbot_training.motion_profile import MotionProfile
from youbot_training.planning import Grid, Trajectory
from youbot_training.replanning import rolling_route


class MotionProfiles(unittest.TestCase):
    def test_profile_respects_the_four_speed_caps(self):
        for speed in (.075,.15,.225,.30):
            p = MotionProfile.for_edge(1.,speed,.8,.6,.25)
            self.assertLessEqual(p.peak,speed)
            self.assertEqual(p.velocity(0.),0.)
            self.assertAlmostEqual(p.velocity(p.duration),0.)
            self.assertAlmostEqual(p.distance(p.duration),1.)
            self.assertLessEqual((p.velocity(.02)-p.velocity(0.))/.02,.8+1e-8)
            self.assertLessEqual(p.velocity(p.duration-.02)/.02,.6+1e-8)

    def test_elective_reversal_detection_ignores_a_planned_wait(self):
        from youbot_training.replanning import reverses_course, timed_velocity
        forward = Trajectory([(0.,1.,0.),(3.,1.5,0.)])
        reverse = Trajectory([(0.,1.,0.),(3.,.5,0.)])
        waiting = Trajectory([(0.,1.,0.),(2.,1.,0.),(4.,1.5,0.)])
        self.assertTrue(reverses_course(forward,reverse,0.))
        self.assertFalse(reverses_course(forward,waiting,0.))
        self.assertEqual(timed_velocity(waiting,(.98,0.),1.,.30),(0.,0.))

    def test_moving_handoff_keeps_velocity_and_rejects_an_unreachable_join(self):
        from youbot_training.replanning import matching_velocity, moving_connector
        points = moving_connector((0.,0.),(.15,0.),(.4,.8),2.,5.,.30,(.8,.8))
        route = Trajectory(points)
        self.assertEqual(route.velocity_at(2.),(.15,0.))
        self.assertTrue(matching_velocity(route,2.,(.15,0.),(.8,.8)))
        self.assertFalse(matching_velocity(route,2.,(-.15,0.),(.8,.8)))
        self.assertLessEqual(max(math.hypot(*v) for v in points.velocities),.30)
        for (t,*_), (u,*__), a,b in zip(points,points[1:],points.velocities,points.velocities[1:]):
            self.assertLessEqual(math.dist(a,b),.8*(u-t)+1e-8)

    def test_head_on_escapes_laterally_when_stopping_is_unsafe(self):
        from youbot_training.planning import segment_safe
        from youbot_training.replanning import lateral_escape, route_issue
        grid = Grid(28,24,.2,[0]*672,(0.,-2.4),robot_radius=0.)
        actor = Trajectory([(0.,3.8,0.),(8.,1.4,0.)])
        start = (1.5,0.)
        self.assertFalse(segment_safe(start,start,0.,8.,[actor],.85))
        path = lateral_escape(grid,start,(.15,0.),(5.,0.),0.,8.,.30,(.8,.8),
                              [actor],.85,(),.55,lambda:False)
        self.assertIsNotNone(path)
        self.assertGreater(abs(path[-1][2]),.85)
        self.assertIsNone(route_issue(grid,Trajectory(path),start,0.,8.,[actor],.85,.01))
        self.assertIsNone(lateral_escape(grid,start,(.15,0.),(5.,0.),0.,8.,.30,(.8,.8),
                                        [actor],.85,[start],.55,lambda:False))

    def test_fixed_cruise_only_stops_at_waits_and_goal(self):
        from youbot_training.motion_profile import cruise_profile
        route = Trajectory(cruise_profile([(0.,0.,0.),(1.,.3,0.),(2.,.6,0.),
                                           (3.,.6,.4),(4.,.6,.4),(5.,.8,.4)],
                                          .15,(.8,.8)))
        self.assertAlmostEqual(math.hypot(*route.velocity_at(2.)),.15)
        self.assertEqual(len(route.stops),4)
        self.assertEqual(route.at(route.end),(.8,.4))
        self.assertEqual(route.velocity_at(route.end),(0.,0.))
        for t in (route.start+i*.025 for i in range(int((route.end-route.start)/.025)-1)):
            self.assertLessEqual(math.dist(route.velocity_at(t),route.velocity_at(t+.025)),.8*.025+1e-8)

    def test_cruise_handoff_matches_nonzero_velocity(self):
        from youbot_training.motion_profile import cruise_profile
        route = Trajectory(cruise_profile([(0.,1.,0.),(1.,1.,.8)],.15,(.8,.8),
                                          initial_velocity=(.15,0.)))
        self.assertEqual(route.at(0.),(1.,0.))
        self.assertEqual(route.velocity_at(0.),(.15,0.))
        self.assertAlmostEqual(math.hypot(*route.velocity_at(3.)),.15)

    def test_nominal_rolling_route_ends_at_goal_and_stops_once(self):
        from youbot_training.replanning import timed_velocity
        grid = Grid(20,5,.2,[0]*100,robot_radius=0.)
        points,stats = rolling_route(grid,(.1,.5),(1.1,.5),1.,.25,.15,9.,[],.85,
                                     motion_limits=(.8,.8),continuous=True,initial_velocity=(.15,0.))
        route = Trajectory(points)
        self.assertEqual(stats['reason'],'success')
        self.assertAlmostEqual(route.samples[-1][1],1.1)
        self.assertAlmostEqual(route.velocity_at(3.)[0],.15)
        self.assertEqual(route.stops,[route.end])
        self.assertEqual(timed_velocity(route,(1.1,.5),route.end,.15),(0.,0.))
        self.assertEqual(timed_velocity(route,(1.1,.5),route.end-.02,.15),(0.,0.))

    def test_fixed_speed_keeps_the_lateral_reserve(self):
        from youbot_training.replanning import lateral_escape, route_issue
        grid = Grid(28,24,.2,[0]*672,(0.,-2.4),robot_radius=0.)
        start = (1.5,0.)
        actor = Trajectory([(0.,3.8,0.),(8.,1.6,0.)])
        path = lateral_escape(grid,start,(.15,0.),(5.,0.),0.,8.,.15,(.8,.8),
                              [actor],.85,(),.55,lambda:False,continuous=True)
        self.assertIsNotNone(path)
        self.assertTrue(all(math.hypot(*v)<=.15+1e-8 for v in path.velocities))
        self.assertIsNone(route_issue(grid,Trajectory(path),start,0.,8.,[actor],.85,.01))

    def test_controller_uses_the_configured_braking_rate_on_a_straight_line(self):
        from youbot_training.replanning import limit_velocity
        self.assertAlmostEqual(limit_velocity((.30,0.),(.21,0.),.1,(.4,.9))[0],.21)
        self.assertAlmostEqual(limit_velocity((.21,0.),(.30,0.),.1,(.4,.9))[0],.25)

    def test_acceleration_changes_the_collision_time(self):
        from youbot_training.planning import motion_segment_safe, segment_safe
        obstacle = Trajectory([(0.,.009,-.15),(3.,.009,2.85)])
        self.assertTrue(segment_safe((0.,0.),(.6,0.),0.,3.,[obstacle],.008))
        self.assertFalse(motion_segment_safe((0.,0.),(.6,0.),0.,3.,[obstacle],.008,(.8,.8)))

    def test_rolling_path_runs_through_multiple_cells_and_stops_at_its_end(self):
        grid = Grid(20,5,.2,[0]*100,robot_radius=0.)
        points,stats = rolling_route(grid,(.1,.5),(3.1,.5),1.,.25,.15,8.,[],.85,
                                     speeds=(.075,.15,.225,.30),motion_limits=(.8,.6))
        path = Trajectory(points)
        self.assertGreater(path.samples[-1][1],1.2,stats)
        self.assertLess(len(path.stops),len(points)//3)
        self.assertEqual(path.velocity_at(path.start),(0.,0.))
        self.assertAlmostEqual(math.hypot(*path.velocity_at(path.end)),0.)
        for t in (path.start+i*.025 for i in range(int((path.end-path.start)/.025)-1)):
            a,b = path.velocity_at(t),path.velocity_at(t+.025)
            self.assertLessEqual(math.dist(a,b),.8*.025+1e-8)

class SceneSpeedProfiles(unittest.TestCase):
    def test_acceleration_stop_and_resume_are_continuous(self):
        from youbot_training.scene_speed import speed_motion

        profile = speed_motion('runner',dict(start=[1.,2.],heading_deg=90.,distance=20.,
            speed=.08,initial_speed=0.,min_speed=.04,max_speed=.22,acceleration=.12,
            deceleration=.20,events=[dict(at=4.,speed=.18),dict(at=12.,stop=3.)]),0.)
        x = profile.position(6.)[0]
        self.assertAlmostEqual(x,1.)
        self.assertEqual(profile.position(13.),profile.position(15.7))
        self.assertGreater(profile.position(17.)[1],profile.position(15.7)[1])
        for begin,_,_,_,_ in profile.phases[1:]:
            eps = 1e-5
            v_before = (profile.position(begin)[1]-profile.position(begin-eps)[1])/eps
            v_after = (profile.position(begin+eps)[1]-profile.position(begin)[1])/eps
            self.assertAlmostEqual(v_before,v_after,places=5)
        self.assertAlmostEqual(profile.position(900.)[1],22.)

    def test_scene_overrides_are_local_and_seeded(self):
        from pathlib import Path
        from youbot_training.scenes import read_scene, scene_motions

        path = Path(__file__).resolve().parents[1]/'config'/'scenes.json'
        overrides = {'lower_oncoming':dict(speed=.06,max_speed=.16)}
        original = scene_motions(read_scene(path,'multi_head_on'),42)
        changed = read_scene(path,'multi_head_on',overrides)
        actual = scene_motions(changed,42)
        self.assertEqual(actual,scene_motions(changed,42))
        self.assertEqual(actual[0],original[0])
        self.assertNotEqual(actual[1].position(8.),original[1].position(8.))
        with self.assertRaisesRegex(ValueError,'unknown object'):
            read_scene(path,'multi_head_on',{'absent':dict(speed=.06)})


if __name__ == '__main__':
    unittest.main()
