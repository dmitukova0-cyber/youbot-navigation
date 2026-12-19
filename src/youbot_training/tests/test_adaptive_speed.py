import math

from youbot_training.planning import _static_cost_to_goal


class SimpleGrid:

    def world(self, cell):
        return cell[0] * .2, cell[1] * .2

    def neighbours(self, cell):
        if cell == (0, 0):
            return [((1, 0), .2)]
        if cell == (1, 0):
            return [((0, 0), .2)]
        return []


def test_multiple_speed_transitions():
    grid = SimpleGrid()

    costs, edges, positions = _static_cost_to_goal(
        grid,
        (1, 0),
        .25,
        .15,
        .1,
        None,
        speeds=(.075, .15, .225, .30)
    )

    ticks = sorted(
        n for cell, n, weight in edges[(0, 0)]
        if cell == (1, 0)
    )

    assert ticks == [3, 4, 6, 11]

    assert math.isclose(
        costs[(0, 0)],
        .2 + .1 * 3 * .25
    )
