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

class SearchDiagnostics(unittest.TestCase):
 def test_original_scene_dense_track_stays_within_search_budget(self):
  width,height=35,30
  origin=(-1.,-3.)
  data=[int(abs(origin[0]+(x+.5)*.2-3.5)<=.35
            and abs(origin[1]+(y+.5)*.2)<=.7)*100
        for y in range(height) for x in range(width)]
  grid=Grid(width,height,.2,data,origin,robot_radius=.55)
  hazard=Trajectory([(i*.2,2.,-2.) for i in range(350)])
  stats={}
  path=space_time_astar(grid,grid.cell(.2,0),grid.cell(5.2,0),[hazard],2.,
                       .25,.14,65.,.85,max_expansions=1000,stats=stats)
  self.assertTrue(path)
  self.assertEqual(stats['reason'],'success')
  self.assertLess(stats['expanded'],1000)
  for a,b in zip(path,path[1:]):
   self.assertTrue(segment_safe(grid.world(a),grid.world(b),2.+a[2]*.25,2.+b[2]*.25,[hazard],.85))

 def test_static_preprocessing_honors_cancel(self):
  grid=Grid(50,50,1.,[0]*2500,robot_radius=0.)
  calls=[]
  def cancelled():
   calls.append(1)
   return len(calls)>1
  stats={}
  path=space_time_astar(grid,(0,0),(49,49),[],0.,horizon=80.,
                       cancelled=cancelled,stats=stats)
  self.assertEqual(path,[])
  self.assertEqual(stats,dict(reason='cancelled',expanded=0))

 def test_cancelled_search_reports_reason(self):
  grid=Grid(10,2,1.,[0]*20,robot_radius=0.)
  hazard=Trajectory([(0.,4.,5.),(20.,4.,5.)])
  stats={}
  path=space_time_astar(grid,(0,0),(9,0),[hazard],0.,horizon=18.,
                       cancelled=lambda: True,stats=stats)
  self.assertEqual(path,[])
  self.assertEqual(stats,dict(reason='cancelled',expanded=0))

if __name__=='__main__': unittest.main()
