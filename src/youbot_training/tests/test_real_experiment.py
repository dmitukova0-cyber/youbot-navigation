"""Проверки защитных условий без ROS master и без издателей команд."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import json
from argparse import Namespace
from youbot_training.real_experiment import Log, path_error
from youbot_training.planning import Grid, Trajectory, space_time_astar

spec=importlib.util.spec_from_file_location('watchdog',str(Path(__file__).parents[1]/'scripts/real_velocity_watchdog.py'))
watchdog=importlib.util.module_from_spec(spec); spec.loader.exec_module(watchdog)

class RealTest(unittest.TestCase):
    def test_watchdog_fails_closed(self):
        self.assertTrue(watchdog.allowed(.1,.1,.1,1.,.35,.55))
        for ages in [(1.,.1,.1),(.1,1.,.1),(.1,.1,1.),(-.1,.1,.1),(float('nan'),.1,.1)]:
            self.assertFalse(watchdog.allowed(*ages,1.,.35,.55))
        self.assertFalse(watchdog.allowed(.1,.1,.1,None,.35,.55))
        self.assertFalse(watchdog.allowed(.1,.1,.1,.2,.35,.55))
    def test_csv_without_measurements(self):
        with tempfile.TemporaryDirectory() as d:
            log=Log(Namespace(output=d,kalman=True,execute=False))
            self.assertEqual((log.root/'data.csv').read_text().count('\n'),1)
            log.row('data',time=1.,x=2.,y=3.)
            log.save('summary',{'success':False}); log.close()
            self.assertFalse(json.loads((log.root/'metadata.json').read_text())['synthetic'])
            self.assertIn('1.0', (log.root/'data.csv').read_text())
    def test_error_to_segment(self):
        self.assertAlmostEqual(path_error(1.,1.,[(0.,0.,0.),(0.,2.,0.)]),1.)
        self.assertIsNone(path_error(1.,1.,[]))
    def test_prediction_changes_planning(self):
        g=Grid(5,3,1.,[0]*15,robot_radius=0.)
        far=Trajectory([(0.,100.,100.),(30.,100.,100.)])
        blocked=Trajectory([(0.,.5,1.5),(30.,.5,1.5)])
        args=dict(start_time=0.,planning_time_step=.5,speed=1.,horizon=10.,dynamic_radius=.6)
        self.assertTrue(space_time_astar(g,(0,1),(4,1),[far],**args))
        self.assertFalse(space_time_astar(g,(0,1),(4,1),[blocked],**args))
if __name__=='__main__': unittest.main()
