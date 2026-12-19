"""Checks for new adapters, future-time evaluation and actual use of predictions."""
import argparse
import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from experiment_common import make_grid, Tracking, Runtime
from analyze_experiments import prediction_errors, prediction_metrics, truth_at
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

    def test_missing_detection_does_not_trigger_forecast_change(self):
        from types import SimpleNamespace as NS
        from experiment_4_astar_kalman import Navigation
        nav = Navigation.__new__(Navigation)
        track = NS(stamp=1.,state=(1.,0.,.1,0.),status=lambda now:'LOST')
        nav.tracking = NS(manager=NS(tracks={1:track}))
        nav.a = NS(forecast_change=.18,velocity_change=.055)
        nav.last_forecasts = {1:Trajectory([(1.,1.,0.),(8.,1.7,0.)])}
        nav.last_measurements = {1:1.}
        nav.last_velocities = {1:(.1,0.)}
        updated = {1:Trajectory([(2.,1.1,0.),(8.,1.1,0.)],margin=.6)}
        self.assertEqual(nav.forecast_change(2.,updated)['ids'],[])
        track.stamp,track.state = 2.,(1.1,0.,0.,0.)
        track.status = lambda now:'TRACKING'
        self.assertEqual(nav.forecast_change(2.,updated)['ids'],[1])

    def test_departing_lost_track_does_not_command_a_look_back(self):
        from types import SimpleNamespace as NS
        from experiment_4_astar_kalman import Navigation
        nav = Navigation.__new__(Navigation)
        nav.a,nav.radius = NS(lidar_layout='front',goal=(4.2,0.)),.85
        track = NS(status=lambda now:'LOST')
        nav.tracking = NS(manager=NS(tracks={1:track}))
        nav.active = Trajectory([(1.,2.,0.),(4.,2.45,0.)])
        forecast = Trajectory([(1.,.4,0.),(9.,.1,0.)],margin=.3)
        nav.turn_heading = None
        nav.obstacle_decisions = {}
        rows = []
        nav.rt = NS(log=NS(row=lambda name,**fields: rows.append((name,fields))))
        self.assertEqual(nav.route_obstacles((2.,0.),1.,{1:forecast},record=True),())
        self.assertEqual(nav.route_obstacles((2.,0.),1.,{1:forecast},record=True),())
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][1]['reason'],'departing_clear')
        track.status = lambda now:'TRACKING'
        self.assertEqual(nav.route_obstacles((2.,0.),1.,{1:forecast},record=True),(forecast,))
        self.assertEqual(rows[-1][1]['reason'],'observed')
        track.status = lambda now:'LOST'
        self.assertEqual(nav.route_turn(0.,(.15,0.),(2.,0.),1.),0.)
        self.assertEqual(nav.route_turn(0.,(0.,0.),(2.,0.),1.),0.)
        nav.active = Trajectory([(1.,2.,0.),(3.,.6,0.)])
        self.assertEqual(nav.route_obstacles((2.,0.),1.,{1:forecast}),(forecast,))

    def test_departing_track_does_not_reblock_start_when_lost_margin_grows(self):
        from types import SimpleNamespace as NS
        from experiment_4_astar_kalman import Navigation
        from youbot_training.replanning import rolling_route

        nav = Navigation.__new__(Navigation)
        nav.radius = .85
        nav.measured_velocity = (0.,0.)
        nav.departure_clearances = {}
        track = NS(stamp=30.898,confirmed=True,state=(0.,0.,-.127,0.),
                   moving=lambda:True,status=lambda now:'PREDICTING' if now<31.9 else 'LOST')
        nav.tracking = NS(manager=NS(tracks={1:track}))
        grid = Grid(25,5,.2,[0]*125,(0.,-.5),robot_radius=0.)
        nav.active = Trajectory([(31.4,2.,0.),(38.2,3.02,0.)])
        for now,distance,margin in ((31.4,1.052,.001),(31.68,1.058,.208),
                                    (31.90,1.068,.424),(38.25,1.205,.6)):
            center = 2.-distance
            forecast = Trajectory([(now,center,0.),(now+8.,center-(.25 if now<32. else 0.),0.)],
                                  margin=margin)
            if now>=38.25:
                nav.active = None
            constraint = nav.departure_constraints((2.,0.),now,{1:forecast},scan_ready=True)[1]
            self.assertAlmostEqual(constraint.departure_margin,.001)
            self.assertEqual(constraint.margin,margin)
            self.assertTrue(segment_safe((2.,0.),(2.15,0.),now,now+1.,[constraint],.85))
            if margin>.2:
                self.assertFalse(segment_safe((2.,0.),(1.86,0.),now,now+1.,[constraint],.85))
        path,stats = rolling_route(grid,(2.,0.),(3.2,0.),38.25,.25,.15,8.,[constraint],.85)
        self.assertTrue(path,stats)

        self.assertFalse(segment_safe((2.35,0.),(2.,0.),38.25,39.25,[constraint],.85))
        self.assertIs(nav.departure_constraints((2.,0.),38.25,{1:forecast},scan_ready=False)[1],forecast)
        returning = Trajectory([(38.25,.795,0.),(46.25,2.4,0.)],margin=.6)
        self.assertIs(nav.departure_constraints((2.,0.),38.25,{1:returning},scan_ready=True)[1],returning)
        self.assertNotIn(1,nav.departure_clearances)
        track.stamp = 38.3
        track.status = lambda now:'TRACKING'
        inbound = Trajectory([(38.3,1.,0.),(46.3,2.4,0.)],margin=.3)
        latest = nav.departure_constraints((2.,0.),38.3,{1:inbound},scan_ready=True)[1]
        self.assertIs(latest,inbound)
        self.assertFalse(segment_safe((2.,0.),(2.,0.),38.3,46.3,[latest],.85))

    def test_exact_goal_must_stay_clear_after_arrival(self):
        from types import SimpleNamespace
        from experiment_4_astar_kalman import calculate_route
        cfg = SimpleNamespace(max_speed=2.,goal=(3.95,2.5),step=.25,horizon=10.,lead=2.)
        grid = Grid(6,5,1.,[0]*30,robot_radius=0.)
        trajectory = Trajectory([(0.,3.95,4.),(5.,3.95,2.5),(10.,3.95,2.5)])
        route,_,stats = calculate_route(grid,cfg,(1.5,2.5),0.,[trajectory],.15)
        self.assertEqual(route,[])
        self.assertEqual(stats['reason'],'exact_goal_blocked')

    def test_future_odom_stops_while_waiting_for_clock(self):
        from types import SimpleNamespace as NS
        from unittest.mock import Mock, patch
        header=NS(stamp=NS(to_sec=lambda: 1.16))
        runtime=Runtime.__new__(Runtime)
        runtime.guard=None
        runtime.rospy=NS(Time=NS(now=lambda:NS(to_sec=lambda:1.)),logwarn_throttle=Mock(),logerr=Mock())
        runtime.a=NS(mode='gazebo',timeout=.5)
        runtime.state={'odom':(NS(header=header),10.)}
        runtime.odom_fault_since=None
        runtime.command=Mock()
        with patch('experiment_common.time.monotonic',return_value=10.05),patch('experiment_common.time.sleep'):
            self.assertIsNone(runtime.snapshot())
        runtime.command.assert_called_once_with()
        with patch('experiment_common.time.monotonic',return_value=12.1):
            with self.assertRaisesRegex(RuntimeError,'future timestamp'):
                runtime.snapshot()

    def test_new_scenes_have_a_safe_geometric_exit_after_the_objects_park(self):
        from youbot_training.scenes import read_scene, scene_motions

        path = Path(__file__).resolve().parents[1]/'config'/'scenes.json'
        start,goal = (.2,0.),(5.2,0.)
        for scene in ('head_on','multi_head_on','overtaking','variable_speed',
                      'mixed_traffic','corridor_head_on'):
            config = read_scene(path,scene)
            args = argparse.Namespace(scene=scene,scene_config=config,bounds=(-1,-3,6,3),
                                      resolution=.2,robot_radius=.4,max_error=.15)
            grid,_ = make_grid(args)
            motions = scene_motions(config,42)
            parked = [motion.position(200.) for motion in motions]
            for motion in motions:
                self.assertGreater(min(math.dist(start,motion.position(k/5.)) for k in range(500)),.85,scene)
            for x in range(grid.width):
                for y in range(grid.height):
                    if any(math.dist(grid.world((x,y)),q)<.85+grid.res/math.sqrt(2) for q in parked):
                        grid.blocked.add((x,y))
            self.assertTrue(astar(grid,grid.cell(*start),grid.cell(*goal)),scene)

    def test_future_truth_never_extrapolates(self):
        truth=[dict(time='1.0',x='0',y='0'),dict(time='1.1',x='1',y='2')]
        self.assertEqual(truth_at(truth,1.1),(1.,2.))
        self.assertIsNone(truth_at(truth,2.))
        self.assertIsNone(truth_at([],1.))
        self.assertAlmostEqual(truth_at(truth,1.05)[0],.5)
        self.assertIsNone(truth_at(truth,1.05,max_gap=.05))

class PotentialTracking(unittest.TestCase):
    def tracker(self, method, no_prediction=False):
        """Сохраняет результаты реального Tracking без ROS master."""
        from types import SimpleNamespace as NS
        import time

        rows, paths = {}, []
        def row(name, **values):
            rows.setdefault(name, []).append(values)
        args = NS(prediction_method=method, no_prediction=no_prediction,
                  noise_std=.01, timeout=.5, frame='odom', number=4,
                  obstacle=(.65, 0., .2, 4.), horizon=6., lead=1.,
                  object_radius=.1)
        rt = NS(a=args, state={}, log=NS(row=row), tracking_updates=0,
                rospy=NS(loginfo=lambda *args: None),
                publish_path=lambda name, route: paths.append(route))
        tracking = Tracking(rt)
        for i in range(12):
            stamp = 5.+i*.1
            header = NS(frame_id='odom', stamp=NS(to_sec=lambda:stamp))
            msg = NS(header=header, point=NS(x=0., y=i*.04))
            rt.state['measurement'] = msg, time.monotonic()
            self.assertTrue(tracking.update(stamp))
        return tracking, rows, paths

    def test_potential_matches_csv_and_published_trajectory(self):
        kalman, _, _ = self.tracker('kalman')
        tracker, rows, paths = self.tracker('potential')
        self.assertEqual(list(tracker.estimate), list(kalman.estimate))
        trajectory = tracker.trajectory(tracker.stamp+8.)
        self.assertGreater(len(trajectory.samples), 5)
        self.assertLess(trajectory.at(tracker.stamp+2.)[0], -.02)
        for sample in rows['predictions'][-5:]:
            self.assertEqual(trajectory.at(sample['target_time']), (sample['x'], sample['y']))
        self.assertEqual(paths[-1], tracker.trajectory(tracker.stamp+3.).samples)

    def test_no_prediction_matches_stationary_planning(self):
        tracker, rows, _ = self.tracker('potential', no_prediction=True)
        trajectory = tracker.trajectory(tracker.stamp+8.)
        for sample in rows['predictions'][-5:]:
            self.assertEqual((sample['x'], sample['y']), trajectory.at(trajectory.start))
            self.assertEqual(sample['prediction_method'], 'stationary')

    def test_potential_changes_space_time_route(self):
        # Одна пара оценок даёт разное время ожидания при пересечении.
        potential, _, _ = self.tracker('potential')
        kalman, _, _ = self.tracker('kalman')
        grid=Grid(14,12,.2,[0]*168,(-1.4,-.6),robot_radius=0.)
        stamp=potential.stamp
        routes=[]
        for tracker in (potential, kalman):
            forecast=tracker.trajectory(stamp+8.)
            path=space_time_astar(grid,(2,7),(8,7),[forecast],stamp,.2,.6,6.,.25)
            self.assertTrue(path)
            self.assertTrue(all(segment_safe(grid.world(a[:2]),grid.world(b[:2]),
                                             stamp+a[2]*.2,stamp+b[2]*.2,[forecast],.25)
                                for a,b in zip(path,path[1:])))
            routes.append(path)
        self.assertNotEqual(*routes)

    def test_scene_starts_motion_from_positive_y(self):
        # Конфигурация второго эксперимента стартует у положительной границы ROI.
        from types import SimpleNamespace
        from experiment_scene import scenario_position
        args=SimpleNamespace(motion_scenario='uniform', object_x=2., object_y=2., object_speed=.12)
        self.assertEqual(scenario_position(args,0.),(2.,2.))
        self.assertLess(scenario_position(args,2.)[1],2.)
        args.motion_scenario='turn'
        x,y=scenario_position(args,2.)
        self.assertGreater(x,2.)
        self.assertLess(y,2.)

    def test_error_metrics_keep_unmatched_horizons(self):
        truth=[dict(time='1.0',x='0',y='0'),dict(time='1.1',x='1',y='2')]
        rows=[dict(time=1.,target_time=1.1,horizon=.1,x=2.,y=2.),
              dict(time=1.,target_time=2.,horizon=1.,x=0.,y=0.)]
        errors=prediction_errors(rows, truth)
        by_horizon=prediction_metrics(rows,errors)
        self.assertEqual(by_horizon['0.1'],dict(count=1,rmse=1.,mae=1.))
        self.assertEqual(by_horizon['1.0'],dict(count=0,rmse=None,mae=None))


if __name__=='__main__': unittest.main()
