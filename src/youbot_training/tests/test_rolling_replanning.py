import math
import unittest

from youbot_training.planning import Grid, Trajectory, segment_safe, space_time_astar
from youbot_training.replanning import rolling_route, route_issue


class RollingSearch(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(24,16,.2,[0]*384,(0.,-1.6),robot_radius=0.)
        self.start,self.goal = (.25,.05),(4.15,.05)

    def test_budget_returns_checked_partial_and_reuses_static_graph(self):
        from unittest.mock import patch
        from youbot_training import planning
        calls = 0

        def budget():
            nonlocal calls
            calls += 1
            return calls>=200

        args = (self.grid,self.grid.cell(*self.start),self.grid.cell(*self.goal),[],0.,.25,.15,8.,.85)
        with patch.object(planning,'_static_cost_to_goal',wraps=planning._static_cost_to_goal) as build:
            self.assertTrue(space_time_astar(*args,allow_partial=True))
            stats = {}
            route = space_time_astar(*args,allow_partial=True,stats=stats,budget_expired=budget)
            self.assertEqual(stats['reason'],'partial_budget')
            self.assertGreater(len(route),1)
            self.assertEqual(build.call_count,1)
            self.assertFalse(space_time_astar(*args,allow_partial=True,cancelled=lambda:True))

    def test_exact_start_and_short_partial_route(self):
        route,stats = rolling_route(self.grid,self.start,self.goal,4.,.25,.15,8.,[],.85)
        self.assertEqual(stats['reason'],'partial')
        self.assertEqual(route[0],(4.,*self.start))
        self.assertGreater(route[-1][1],1.)
        self.assertLessEqual(route[-1][0],12.)
        for a,b in zip(route,route[1:]):
            self.assertLessEqual(math.dist(a[1:],b[1:]),.15*(b[0]-a[0])+1e-8)

    def test_blocked_static_goal_at_horizon_can_still_make_safe_progress(self):
        obstacle = Trajectory([(0.,4.15,.05),(8.,4.15,.05)])
        route,stats = rolling_route(self.grid,self.start,self.goal,0.,.25,.15,8.,[obstacle],.85)
        self.assertEqual(stats['reason'],'partial')
        self.assertGreater(route[-1][1],1.)
        self.assertTrue(segment_safe(route[-1][1:],route[-1][1:],route[-1][0],8.,[obstacle],.85))

    def test_alternative_leaves_blocked_initial_route_with_protection(self):
        start,goal=(.4,0.),(3.9,0.)
        obstacle=Trajectory([(0.,1.43,0.),(8.,1.43,0.)])
        route,stats=rolling_route(self.grid,start,goal,0.,.25,.15,8.,[obstacle],.85)
        self.assertGreater(len(route),1,stats)
        self.assertGreater(max(abs(p[2]) for p in route),.30)
        self.assertIsNone(route_issue(self.grid,Trajectory(route),start,0.,8.,[obstacle],.85,.2))
        self.assertEqual(route_issue(self.grid,Trajectory([(0.,*start),(8.,1.59,0.)]),start,0.,8.,
                                     [obstacle],.85,.2),'predicted_conflict')

    def test_lost_prediction_keeps_curve_until_its_deadline(self):
        from youbot_training.replanning import bounded_prediction
        last = Trajectory([(0.,1.,0.),(1.,1.,.4),(2.,1.4,.7),(5.,4.,.7)])
        route = bounded_prediction(last,1.,2.5,8.,.3)
        self.assertEqual(route.at(2.),last.at(2.))
        self.assertEqual(route.at(8.),last.at(2.5))
        self.assertEqual(route.margin,.3)
        self.assertEqual(bounded_prediction(last,4.,2.5,8.,.3).at(4.),last.at(2.5))

    def test_lost_object_on_the_side_can_be_excluded_when_receding(self):
        from youbot_training.replanning import track_relevance
        forecast = Trajectory([(0.,2.2,1.8),(3.,2.2,2.1),(8.,2.2,2.1)],margin=.3)
        ego = Trajectory([(0.,2.,0.),(2.,2.3,0.),(5.,2.75,0.)])
        self.assertEqual(track_relevance(forecast,ego,(2.15,0.),1.,.85),'departing_clear')
        returning = Trajectory([(0.,2.,0.),(2.,2.3,0.),(5.,2.2,2.1)])
        self.assertEqual(track_relevance(forecast,returning,(2.15,0.),1.,.85),'route_conflict')

    def test_lost_objects_are_retained_if_close_or_closing(self):
        from youbot_training.replanning import track_relevance
        ego = Trajectory([(0.,2.,0.),(5.,2.75,0.)])
        close = Trajectory([(0.,2.2,.7),(5.,2.2,1.3)],margin=.3)
        incoming = Trajectory([(0.,2.2,2.5),(5.,2.2,1.5)],margin=.3)
        self.assertEqual(track_relevance(close,ego,(2.,0.),0.,.85),'inside_clearance')
        self.assertEqual(track_relevance(incoming,ego,(2.,0.),0.,.85),'closing')

    def test_relative_velocity_accounts_for_the_robot(self):
        from youbot_training.replanning import track_relevance
        ego = Trajectory([(0.,.1,0.),(8.,1.7,0.)])
        ahead = Trajectory([(0.,1.6,0.),(8.,2.4,0.)])
        self.assertEqual(track_relevance(ahead,ego,(.1,0.),0.,.85),'closing')

    def test_lost_actor_can_still_intersect_the_space_time_route(self):
        from youbot_training.replanning import bounded_prediction, departed_from_track
        last = Trajectory([(0.,1.,1.3),(2.,2.,.05),(4.,3.,-1.)])
        lost = bounded_prediction(last,1.,3.,9.,.1)
        ego = Trajectory([(1.,1.8,.05),(4.,2.25,.05)])
        self.assertFalse(departed_from_track(lost,ego,(1.8,.05),1.,.85))
        self.assertEqual(route_issue(self.grid,ego,(1.8,.05),1.,4.,[lost],.85,.15),
                         'predicted_conflict')

    def test_turn_is_rejected_if_the_observed_crossing_reaches_the_stopped_robot(self):
        from youbot_training.replanning import safe_scan_turn
        robot = (1.763,.168)
        crossing = Trajectory([(0.,2.,-.79),(4.,2.,-.31)])
        self.assertTrue(segment_safe(robot,robot,0.,.65,[crossing],.85))
        self.assertFalse(safe_scan_turn(robot,0.,.52,.65,[crossing],.85))
        self.assertTrue(safe_scan_turn(robot,0.,.15,0.,[crossing],.85))

    def test_handoff_does_not_assume_progress_during_a_turn(self):
        from youbot_training.replanning import handoff_anchor
        route = Trajectory([(0.,.4,0.),(4.,1.,0.)])
        self.assertEqual(handoff_anchor(route,(.4,0.),.65,False),(.4,0.))
        self.assertGreater(handoff_anchor(route,(.4,0.),.65,True)[0],.4)

    def test_urgent_handoff_cannot_be_vetoed_by_cost_while_holding_is_unsafe(self):
        from youbot_training.replanning import require_cost_improvement
        self.assertFalse(require_cost_improvement(None,False,'predicted_conflict',False))
        self.assertTrue(require_cost_improvement(None,False,'predicted_conflict',True))
        self.assertTrue(require_cost_improvement(None,False,'better_route_check',False))

    def test_candidate_endpoint_cannot_be_occupied_after_the_last_waypoint(self):
        route = Trajectory([(0.,.4,0.),(1.,.55,0.)])
        crossing = Trajectory([(0.,1.5,1.3),(1.,1.5,1.),(4.,.55,0.)])
        self.assertTrue(segment_safe((.4,0.),(.55,0.),0.,1.,[crossing],.85))
        self.assertEqual(route_issue(self.grid,route,(.4,0.),0.,4.,[crossing],.85,.15),
                         'predicted_conflict')

    def test_shorter_coverage_does_not_get_extrapolated(self):
        obstacle=Trajectory([(0.,4.3,1.),(3.,4.3,1.)])
        route,_=rolling_route(self.grid,self.start,self.goal,0.,.25,.15,8.,[obstacle],.85)
        self.assertLessEqual(route[-1][0],3.)
        self.assertFalse(space_time_astar(self.grid,self.grid.cell(*self.start),
                         self.grid.cell(*self.goal),[obstacle],0.,.25,.15,8.,.85))


if __name__ == '__main__':
    unittest.main()
