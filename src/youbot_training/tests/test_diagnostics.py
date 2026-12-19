import csv
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_rolling_replanning import trajectory_plots
from analyze_scene_matrix import replanning_metrics
from experiment_2_kalman import experiment
from experiment_4_astar_kalman import Navigation
from experiment_common import Results
from youbot_training.planning import Grid, Trajectory, astar
from youbot_training.prediction import KalmanCV, PotentialForcePredictor, StaticObstacles
from youbot_training.scenes import ray_box, read_scene, rectangles, scene_motions
from youbot_training.tracks import TrackSet


class DiagnosticsTests(unittest.TestCase):
    def test_astar_trace_matches_search(self):
        grid = Grid(8,8,.2,[0]*64,robot_radius=0.)
        args = grid,(0,0),(7,7)
        stats,expanded = {},[]
        self.assertEqual(astar(*args),astar(*args,stats=stats,expanded_nodes=expanded))
        self.assertEqual(stats,dict(reason='success',expanded=len(expanded)))
        self.assertEqual(expanded[0],((0,0),0.))
        self.assertNotIn((7,7),[cell for cell,_ in expanded])

    def test_kalman_per_track_prior_gain_and_posterior(self):
        a,b = TrackSet(.1,.0025),TrackSet(.1,.0025)
        for stamp,point in ((1.,(1.,0.)),(1.2,(1.1,0.))):
            a.update(stamp,[point])
            records = {}
            b.update(stamp,[point],diagnostics=records)
            np.testing.assert_array_equal(a.tracks[1].state,b.tracks[1].state)
            np.testing.assert_array_equal(a.tracks[1].filter.P,b.tracks[1].filter.P)
        record = records[1]
        k = np.array(record['gain'])
        self.assertEqual(k.shape,(4,2))
        np.testing.assert_allclose(np.array(record['state_prior'])+k@record['innovation'],
                                   record['state_posterior'])
        self.assertEqual(np.array(record['p_prior']).shape,(4,4))
        self.assertEqual(np.array(record['p_posterior']).shape,(4,4))
        prior = {}
        b.tracks[1].filter.predict(.2,diagnostics=prior)
        self.assertEqual(set(prior),{'state_prior','p_prior'})

    def test_potential_components_reconstruct_acceleration(self):
        model = PotentialForcePredictor()
        obstacles = StaticObstacles([[(.45,-1.,.8,1.)],[(-.2,.6,.2,1.)]])
        args = (0.,0.,.1,.1),4.,1.,obstacles,(.2,.1)
        logged = []
        self.assertEqual(model.predict(*args),model.predict(*args,diagnostics=logged.append))
        first = logged[0]
        self.assertEqual([x['source'] for x in first['repulsion']],[1,2])
        parts = [first['recovery']]+[x['acceleration'] for x in first['repulsion']]
        np.testing.assert_allclose(np.sum(parts,axis=0),first['total_before'])
        np.testing.assert_allclose(model.limit(*first['total_before'],model.max_object_acceleration),
                                   first['total_after'])

    def test_snapshots_link_request_and_plan_in_each_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Results.__new__(Results)
            log.root,log.files = Path(directory),{}
            nav = Navigation.__new__(Navigation)
            nav.rt = SimpleNamespace(plans=3,log=log)
            nav.search = SimpleNamespace(number=9,plan_id=3)
            obstacle = Trajectory([(5.,1.,2.),(7.,2.,3.)],margin=.2)
            nav.save_snapshot('search',5.,(.4,.1),2,4.9,((7,obstacle),))
            nav.save_snapshot('acceptance',6.,(.5,.2),2,5.9,())
            log.close()

            def read(name):
                with (log.root/f'{name}.csv').open() as stream:
                    return list(csv.DictReader(stream))

            self.assertEqual([(r['phase'],r['obstacle_count']) for r in read('plan_snapshots')],
                             [('search','1'),('acceptance','0')])
            self.assertEqual({(r['request_id'],r['plan_id'],r['track_id'],r['margin'])
                              for r in read('plan_forecasts')},{('9','3','7','0.2')})

    def test_plan_counters_and_reaction_match_track(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'tracking.csv').write_text('time,track_id\n1,7\n')
            (path/'replanning.csv').write_text(
                'time,request_id,event,trigger,track_ids\n'
                '2,1,requested,new_obstacle,[8]\n'
                '3,1,rejected,new_obstacle,[8]\n'
                '4,2,requested,predicted_conflict,[7]\n'
                '5,2,accepted,predicted_conflict,[7]\n'
                '6,3,failed,unsafe_hold,[7]\n')
            plans = [dict(plan_id=i,success=result)
                     for i,result in enumerate(('True','True','False'),1)]
            metrics = replanning_metrics(path,plans)
            self.assertEqual([metrics[f'replan_{name}'] for name in
                              ('calculated','accepted','rejected','failed')],[1,1,1,1])
            self.assertEqual(metrics['reaction_request_seconds'],3.)
            self.assertEqual(metrics['reaction_accepted_seconds'],4.)

    def test_plan_selection_draws_search_and_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'path.csv').write_text('plan_id,target_time,x,y\n1,0,0,0\n1,2,2,0\n'
                                         '2,5,0,0\n2,7,2,1\n3,6,0,0\n3,8,2,-1\n')
            (path/'plan_snapshots.csv').write_text(
                'plan_id,phase,previous_plan_id,robot_x,robot_y\n3,acceptance,2,0,0\n')
            (path/'plan_forecasts.csv').write_text(
                'plan_id,phase,track_id,target_time,x,y,margin\n'
                '3,search,7,5,2,2,0.1\n3,acceptance,7,6,2,1,0.2\n')
            (path/'truth.csv').write_text('time,x,y\n6,2,1\n')
            names = []
            def capture(fig,folder,name):
                from matplotlib import pyplot as plt
                if name.startswith('plan_'):
                    labels = fig.axes[0].get_legend_handles_labels()[1]
                    self.assertIn('Предыдущий 2',labels)
                    self.assertIn('#7 расчёт',labels)
                    self.assertIn('#7 принятие',labels)
                names.append(name)
                plt.close(fig)
            metadata = dict(scene='test',static_boxes=[],start=(0.,0.),goal=(2.,0.))
            events = [dict(plan_id='2',request_id='1',time='5'),
                      dict(plan_id='3',request_id='2',time='6')]
            with patch('analyze_rolling_replanning.save',side_effect=capture):
                trajectory_plots(path,path,metadata,0.,[],events,{'3'})
            self.assertEqual(names,['01_routes','02_space_time','plan_3_xy','plan_3_xyt'])

    def test_new_scene_initial_occlusion_and_turn(self):
        config_path = Path(__file__).resolve().parents[1]/'config'/'scenes.json'
        observer = (.2,0.)
        for name in ('sudden_crossing','sudden_multi_crossing'):
            config = read_scene(config_path,name)
            boxes = rectangles(config['boxes'])
            for motion in scene_motions(config,42):
                start = motion.position(0.)
                distance = math.dist(observer,start)
                direction = tuple((b-a)/distance for a,b in zip(observer,start))
                self.assertLess(min(ray_box(observer,direction,box) for box in boxes),
                                distance-.2)
                self.assertLess(start[1]*motion.position(45.)[1],0.)
        config = read_scene(config_path,'unexpected_turn')
        motion, = scene_motions(config,42)
        self.assertAlmostEqual(motion.position(2.)[1],motion.position(8.)[1])
        self.assertGreater(motion.position(12.)[1],motion.position(16.)[1])
        self.assertLess(motion.position(27.)[1],0.)

    def test_stationary_recording_uses_zero_motion_and_ros_duration(self):
        rt = Mock()
        rt.a = SimpleNamespace(start=(0.,0.),goal=(0.,0.),without_person=False,
                               stationary_robot=True,observation_duration=2.)
        rt.snapshot.side_effect = [(4.,0.,0.,0.,None),(6.,0.,0.,0.,None)]
        with patch('experiment_2_kalman.Tracking') as tracker, patch('experiment_2_kalman.time.sleep'):
            experiment(rt)
        self.assertEqual(rt.status,'observation_complete')
        self.assertEqual(rt.command.call_count,2)
        self.assertTrue(all(call.args==() for call in rt.command.call_args_list))
        self.assertEqual([call.args for call in tracker.return_value.update.call_args_list],[(4.,),(6.,)])


if __name__ == '__main__':
    unittest.main()
