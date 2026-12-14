import unittest, math
from youbot_training.planning import Grid, astar
class TestAstar(unittest.TestCase):
 def test_empty(self):
  g=Grid(10,10,.2,[0]*100,robot_radius=0)
  p=astar(g,(1,1),(7,7))
  self.assertEqual(len(p),7)
 def test_wall_and_gap(self):
  data=[0]*100
  for y in range(9): data[y*10+5]=100
  g=Grid(10,10,1,data,robot_radius=0)
  p=astar(g,(1,1),(8,1))
  self.assertTrue(p); self.assertIn((5,9),p)
  data[95]=100
  self.assertEqual(astar(Grid(10,10,1,data,robot_radius=0),(1,1),(8,1)),[])
 def test_corner(self):
  self.assertEqual(astar(Grid(2,2,1,[0,100,100,0],robot_radius=0),(0,0),(1,1)),[])
 def test_footprint_unknown_rotation(self):
  data=[0]*100; data[55]=-1
  g=Grid(10,10,.2,data,origin=(3,-2),yaw=.7,robot_radius=.3)
  self.assertFalse(g.free((4,5)))
  self.assertEqual(g.cell(*g.world((2,3))),(2,3))
if __name__=='__main__': unittest.main()
