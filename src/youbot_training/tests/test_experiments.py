"""Checks for new adapters, future-time evaluation and actual use of predictions."""
import argparse
import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from experiment_common import make_grid, Tracking
from analyze_experiments import truth_at
from youbot_training.planning import astar, space_time_astar, Grid, Trajectory, segment_safe

class Experiments(unittest.TestCase):
    def test_static_route_clears_inflated_box(self):
        a=argparse.Namespace(bounds=[-1,-3,6,3],resolution=.2,number=1,obstacle=[2,0,.8,1.6],robot_radius=.4,max_error=.15)
        grid,data=make_grid(a)
        route=astar(grid,grid.cell(.2,0),grid.cell(4.2,0))
        self.assertTrue(route)
        self.assertTrue(all(grid.free(c) for c in route))
        self.assertGreater(max(abs(grid.world(c)[1]) for c in route),1.3)
        for c,d in zip(route,route[1:]): self.assertIn(d,[n for n,cost in grid.neighbours(c)])
    def test_prediction_changes_timed_route(self):
        grid=Grid(9,3,1,[0]*27,robot_radius=0)
        crossing=Trajectory([(0,4.5,-2.5),(10,4.5,7.5)])
        frozen=Trajectory([(0,4.5,-3.5),(10,4.5,-3.5)])
        predicted=space_time_astar(grid,(0,1),(8,1),[crossing],0,1,1,10,.6)
        baseline=space_time_astar(grid,(0,1),(8,1),[frozen],0,1,1,10,.6)
        self.assertTrue(predicted); self.assertTrue(baseline); self.assertNotEqual(predicted,baseline)
        self.assertTrue(all(segment_safe(grid.world(a[:2]),grid.world(b[:2]),a[2],b[2],[crossing],.6) for a,b in zip(predicted,predicted[1:])))
    def test_measurement_newer_than_robot_snapshot_is_deferred(self):
        from types import SimpleNamespace as NS
        import time
        rt=NS(a=NS(noise_std=.05),state={'measurement':(NS(header=NS(stamp=NS(to_sec=lambda:10.001))),time.monotonic())})
        tracker=Tracking(rt)
        self.assertFalse(tracker.update(10.))
        self.assertIsNone(tracker.estimate)

    def test_future_truth_never_extrapolates(self):
        truth=[dict(time='1.0',x='0',y='0'),dict(time='1.1',x='1',y='2')]
        self.assertEqual(truth_at(truth,1.1),(1.,2.))
        self.assertIsNone(truth_at(truth,2.))
        self.assertIsNone(truth_at([],1.))
        self.assertAlmostEqual(truth_at(truth,1.05)[0],.5)
        self.assertIsNone(truth_at(truth,1.05,max_gap=.05))

if __name__=='__main__': unittest.main()
