import math
import unittest

from youbot_training.planning import Grid, Trajectory, segment_safe, space_time_astar
from youbot_training.tracks import TrackSet, associate, fit_box_center
from youbot_training.scenes import SCENES, disc_observed_clear, point_clearance, read_scene, rectangles, scene_motions
from pathlib import Path


class TrackTests(unittest.TestCase):
    def test_assignment_maximizes_matches_then_minimizes_total_cost(self):
        self.assertEqual(associate([[1., 2.], [1.1, math.inf]]), [(0, 1), (1, 0)])

    def test_crossing_keeps_velocity_identity(self):
        manager = TrackSet(.1, .0004)
        for i in range(24):
            now = 1.+i*.1
            points = [(-.6+i*.06, -.06), (.6-i*.06, .06)]
            if i % 2:
                points.reverse()
            manager.update(now, points)
        self.assertEqual(len(manager.tracks), 2)
        by_id = manager.tracks
        self.assertGreater(by_id[1].state[2], .4)
        self.assertLess(by_id[2].state[2], -.4)

    def test_fragment_requires_confirmation(self):
        manager=TrackSet(.1,.0004)
        manager.update(1.,[(3.5,.4)])
        manager.update(1.1,[(3.53,.4)])
        self.assertFalse(manager.seen_confirmed)
        manager.update(1.5,[])
        self.assertEqual(manager.tracks,{})

    def test_measured_stationarity_prevents_potential_wall_push(self):
        from youbot_training.prediction import PotentialForcePredictor,StaticObstacles
        manager=TrackSet(.1,.0004)
        for i in range(10):
            manager.update(1.+i*.1,[(3.1,1.14+.00001*i)])
        track=manager.tracks[1]
        self.assertTrue(track.confirmed)
        terrain=StaticObstacles([[(2.5,1.53,3.5,1.81)]])
        forecast=track.future(1.9,11.9,'potential',PotentialForcePredictor(),terrain,'mean')
        self.assertEqual(forecast.samples[0][1:],forecast.samples[-1][1:])

    def test_occlusion_preserves_obstacle_and_reacquires(self):
        manager = TrackSet(.1, .0004)
        for i in range(8):
            manager.update(1.+i*.1, [(i*.02, 0.)])
        track = manager.tracks[1]
        manager.update(2.25, [])
        self.assertEqual(track.status(2.25), 'PREDICTING')
        self.assertGreater(track.margin(2.25), 0.)
        manager.update(2.9, [])
        self.assertEqual(track.status(2.9), 'LOST')
        self.assertGreaterEqual(track.margin(2.9), track.margin(2.25))
        self.assertTrue(track.future(2.9, 4., 'kalman', None, None, 'mean').samples)
        manager.update(3., [(.4, 0.)])
        self.assertIs(manager.tracks[1], track)
        self.assertEqual(track.status(3.), 'TRACKING')
        self.assertFalse(manager.update(2.5, [(5.,5.)]))
        self.assertEqual(len(manager.tracks), 1)

    def test_lidar_clipped_face_uses_the_visible_edge(self):
        # Лучи отсекает ближний экран перед началом кластера.
        points = [(3.05, 1.65+i*.025) for i in range(9)]
        x,y = fit_box_center(points, (0.,0.), .4, True, False)
        self.assertAlmostEqual(x,3.25)
        self.assertAlmostEqual(y,1.65)

    def test_occlusion_cannot_clear_a_track_without_rays_through_the_area(self):
        angles = 360
        ranges = [6.]*angles
        args = ((2.,0.), .3, (0.,0.), 0., -math.pi, math.tau/angles)
        self.assertTrue(disc_observed_clear(*args,ranges,6.))
        ranges[angles//2] = 1.1
        self.assertFalse(disc_observed_clear(*args,ranges,6.))
        self.assertFalse(disc_observed_clear((0.,2.),.3,(0.,0.),0.,-math.pi/2,
                                            math.tau/angles,[6.]*180,6.))

    def test_every_track_is_checked_with_its_own_margin(self):
        a=Trajectory([(0.,4.,4.),(6.,4.,4.)])
        b=Trajectory([(0.,2.5,1.05),(6.,2.5,1.05)], margin=.25)
        grid=Grid(6,1,1.,[0]*6,robot_radius=0.)
        self.assertTrue(space_time_astar(grid,(0,0),(5,0),[a],0.,1.,1.,6.,.4))
        self.assertFalse(space_time_astar(grid,(0,0),(5,0),[a,b],0.,1.,1.,6.,.4))
        self.assertFalse(segment_safe((2.,.5),(3.,.5),2.,3.,[a,b],.4))


class SceneTests(unittest.TestCase):
    def test_motion_models_are_separated_from_statics_and_each_other(self):
        path=Path(__file__).resolve().parents[1]/'config'/'scenes.json'
        for scene in SCENES:
            config=read_scene(path,scene)
            if scene == 'original':
                continue
            boxes=rectangles(config['boxes'])
            for seed in (42,101,202,303):
                motions=scene_motions(config,seed)
                for tick in range(801):
                    points=[m.position(tick*.1) for m in motions]
                    for i,p in enumerate(points):
                        self.assertTrue(-.7<=p[0]<=5.7 and -2.7<=p[1]<=2.7,(scene,p))
                        for box in boxes:
                            self.assertGreater(point_clearance(p,box),.2*math.sqrt(2),
                                               (scene,motions[i].name,p,box))
                        for q in points[:i]:
                            self.assertGreater(math.hypot(p[0]-q[0],p[1]-q[1]),.4*math.sqrt(2),
                                               (scene,p,q))
