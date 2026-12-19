"""Проверки модели потенциальных сил без ROS."""
import math
import unittest

import numpy as np

from youbot_training.planning import Grid, Trajectory, segment_safe, space_time_astar
from youbot_training.prediction import PotentialForcePredictor, StaticObstacles


class PotentialTests(unittest.TestCase):
    def test_constant_velocity_and_exact_end(self):
        state = np.array([1., 2., .3, -.4])
        model = PotentialForcePredictor(prediction_step=.07)
        route = model.predict(state, 1_700_000_000., .3)
        traj = Trajectory(route)
        self.assertEqual(traj.start, 1_700_000_000.)
        self.assertEqual(traj.end, traj.start + .3)
        self.assertGreater(len(route), 2)
        np.testing.assert_allclose(route[-1][1:], [1.09, 1.88])
        np.testing.assert_array_equal(state, [1., 2., .3, -.4])

    def test_stationary_object_does_not_start_moving(self):
        wall = StaticObstacles([[(.4, -1., .6, 1.)]])
        model = PotentialForcePredictor()
        self.assertTrue(all((x, y) == (0., 0.) for _, x, y in
                            model.predict((0., 0., 0., 0.), 1., 2., wall)))

    def test_repulsion_direction_cutoff_and_symmetry(self):
        model = PotentialForcePredictor(object_radius=0.)
        right = [(.3, -1., .5, 1.)]
        left = [(-.5, -1., -.3, 1.)]
        self.assertLess(model.repulsion((0., 0.), StaticObstacles([right]))[0], 0.)
        self.assertEqual(model.repulsion((-2., 0.), StaticObstacles([right])), (0., 0.))
        np.testing.assert_allclose(model.repulsion((0., 0.), StaticObstacles([right, left])), [0., 0.])

    def test_curvature_and_reproducibility(self):
        wall = StaticObstacles([[(.55, -1., .9, 2.)]])
        model = PotentialForcePredictor(object_radius=.1)
        route = model.predict((0., 0., 0., .3), 5., 2., wall)
        self.assertLess(route[-1][1], -.02)
        self.assertGreater(route[-1][2], .5)
        self.assertEqual(route, model.predict((0., 0., 0., .3), 5., 2., wall))

    def test_rotated_occupancy_and_single_force_per_wall(self):
        geom = StaticObstacles.from_grid(2, 1, .5, [100, 100], (2., 3.), math.pi/2)
        model = PotentialForcePredictor(object_radius=0.)
        x, y = model.repulsion((2.3, 3.5), geom)
        self.assertGreater(x, 0.)
        self.assertAlmostEqual(y, 0.)
        rectangle = StaticObstacles([[(1.5, 3., 2., 4.)]])
        np.testing.assert_allclose((x, y), model.repulsion((2.3, 3.5), rectangle), atol=1e-12)

    def test_contact_and_initial_overlap(self):
        wall = StaticObstacles([[(.31, -.5, .32, .5)]])
        model = PotentialForcePredictor(repulsive_gain=0., object_radius=.25,
                                        prediction_step=.2, max_object_speed=1.)
        route = model.predict((0., 0., 1., 0.), 1., 2., wall)
        self.assertTrue(all(x <= .06 and y == 0. for _, x, y in route))
        overlap = model.predict((.315, 0., 1., 0.), 1., 2., wall)
        self.assertTrue(all(x == .315 for _, x, _ in overlap))

    def test_bounds_and_stability(self):
        model = PotentialForcePredictor(prediction_step=.3, relaxation_time=.01,
                                        max_object_speed=.65, max_object_acceleration=.4)
        route = model.predict((0., 0., 0., 0.), 1., 30., desired=(10., 0.))
        speeds = [(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(route, route[1:])]
        self.assertTrue(all(0 <= speed <= .650000000001 for speed in speeds))
        self.assertTrue(all(abs(b-a) <= .4*.3+1e-10 for a,b in zip(speeds, speeds[1:])))
        self.assertTrue(all(math.isfinite(v) for row in route for v in row))

    def test_invalid_inputs(self):
        model = PotentialForcePredictor()
        for state, stamp, horizon in [
            ((0., 0., 0., math.nan), 1., 2.), ((0., 0.), 1., 2.),
            ((0., 0., 0., 0.), math.inf, 2.), ((0., 0., 0., 0.), 1., 0.),
            ((0., 0., 0., 0.), 1e30, 2.), ((0., 0., 0., 0.), 1., 1e12)
        ]:
            with self.subTest(state=state, stamp=stamp, horizon=horizon):
                with self.assertRaises(ValueError):
                    model.predict(state, stamp, horizon)
        # У крупного шага тоже должен быть предел числа внутренних итераций.
        with self.assertRaises(ValueError):
            PotentialForcePredictor(prediction_step=1e12).predict((0., 0., 0., 0.), 1., 1e12)
        for kwargs in ({'prediction_step': 0.}, {'repulsive_gain': -1.},
                       {'object_radius': math.nan}, {'relaxation_time': math.inf}):
            with self.assertRaises(ValueError):
                PotentialForcePredictor(**kwargs)


class DenseTrajectoryPlanningTests(unittest.TestCase):
    def test_goal_occupied_at_last_sample_skips_search(self):
        class CountingGrid(Grid):
            expansions = 0

            def neighbours(self, cell):
                self.expansions += 1
                return super().neighbours(cell)

        grid = CountingGrid(9, 3, 1., [0]*27, robot_radius=0.)
        points = [(k*.2, 8.5, 1.5+(40-k)*.08) for k in range(41)]
        trajectory = Trajectory(points)
        self.assertEqual(space_time_astar(grid, (0, 1), (8, 1), [trajectory], 0.,
                                          .2, 1.25, 8., .5), [])
        self.assertEqual(grid.expansions, 0)

    def test_segment_checks_only_relevant_intervals_including_interior_sample(self):
        points = [(i*.25, 0., 0. if i == 7 else 2.) for i in range(30)]
        trajectory = Trajectory(points)
        self.assertFalse(segment_safe((-1., 0.), (1., 0.), 1.5, 2., [trajectory], .1))
        self.assertTrue(segment_safe((-1., 0.), (1., 0.), 2., 2.5, [trajectory], .1))
        self.assertEqual(trajectory.at(1.75), (0., 0.))


if __name__ == '__main__':
    unittest.main()
