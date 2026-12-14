import unittest
from youbot_training.planning import Grid,Trajectory,astar,space_time_astar,segment_safe
class TestTime(unittest.TestCase):
 def test_crossing_and_wait(self):
  g=Grid(7,1,1,[0]*7,robot_radius=0)
  obj=Trajectory([(0,3.5,-3),(6,3.5,3),(12,3.5,9)])
  static=astar(g,(0,0),(6,0))
  self.assertFalse(segment_safe(g.world(static[3]),g.world(static[4]),3,4,[obj],.7))
  p=space_time_astar(g,(0,0),(6,0),[obj],0,1,1,12,.7)
  self.assertTrue(p)
  self.assertTrue(any(a[:2]==b[:2] for a,b in zip(p,p[1:])))
  for a,b in zip(p,p[1:]): self.assertTrue(segment_safe(g.world(a),g.world(b),a[2],b[2],[obj],.7))
  print('WAIT scenario:',p)
 def test_swap(self):
  obj=Trajectory([(0,1,0),(1,0,0)])
  self.assertFalse(segment_safe((0,0),(1,0),0,1,[obj],.1))
 def test_horizon(self):
  g=Grid(10,1,1,[0]*10,robot_radius=0)
  self.assertEqual(space_time_astar(g,(0,0),(9,0),[Trajectory([(0,5,8),(1,5,8)])],0,1,1,12,.2),[])
 def test_speed(self):
  g=Grid(5,5,.2,[0]*25,robot_radius=0)
  p=space_time_astar(g,(0,0),(4,4),[Trajectory([(0,9,9),(12,9,9)])],0,.2,.5,12,.2)
  self.assertTrue(p)
  import math
  for a,b in zip(p,p[1:]): self.assertLessEqual(math.hypot(a[0]-b[0],a[1]-b[1])*.2/((b[2]-a[2])*.2),.5+1e-8)
if __name__=='__main__': unittest.main()
