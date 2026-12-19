import pytest

from app.domain.route import Route, parse_links, parse_nodes, parse_train
from tests.conftest import GRADES, N_NODES, NODE_SPACING_M, ROUTE_LENGTH_M


def test_route_follows_the_trains_path(route):
    assert route.length_m == pytest.approx(ROUTE_LENGTH_M)
    assert route.path_nodes == list(range(1, N_NODES + 1))
    assert route.cum[1] == pytest.approx(NODE_SPACING_M)


def test_return_trip_runs_backwards_with_grades_flipped(route_files):
    back, _ = route_files.load("return")
    assert back.path_nodes == list(range(N_NODES, 0, -1))
    assert back.path_grades[0] == pytest.approx(-GRADES[-1])


def test_train_length_is_the_sum_of_its_vehicles(route):
    assert route.train.length_m == pytest.approx(5 * 19.6)  # 3 locomotives + 2 cars


def test_speed_limit_is_the_lowest_under_the_whole_train(route):
    assert route.speed_limit(1000.0) == 20.0
    # the tip has entered the 10 m/s half
    assert route.speed_limit(2510.0) == 10.0


def test_speed_limit_holds_until_the_tail_leaves_a_slow_section(route_files):
    back, _ = route_files.load("return")  # 10 m/s half first, then 20 m/s
    assert back.speed_limit(2510.0) == 10.0  # tip at 20 m/s, tail still in the 10 m/s half
    assert back.speed_limit(2600.0) == 20.0


def test_lookahead_limit_is_zero_when_the_route_ends_inside_the_window(route):
    grades, limits = route.lookahead(ROUTE_LENGTH_M - 700.0)
    assert limits == [10.0, 0.0, 0.0]
    assert len(grades) == 3


def test_next_stop_is_the_next_station_or_the_end(route):
    assert route.next_stop(1000.0) == pytest.approx(1500.0)
    assert route.next_stop(3000.0) == pytest.approx(2000.0)


def test_a_path_node_without_links_is_rejected(route):
    nodes = {n.id: n for n in route.nodes.values()}
    train = parse_train("t\n1\n1\t1,99\t0\t0.25\t3,1213,0.9,4,0.0024,15.02,19.6,60,1\n")
    with pytest.raises(ValueError, match="99"):
        Route(nodes, route.links, train)


def test_scales_in_the_header_are_applied():
    nodes = parse_nodes("t\n2\t2\t3\n1\t1\t1\t1\n2\t2\t2\t0\n")
    assert (nodes[2].x, nodes[2].y, nodes[1].is_terminal) == (4.0, 6.0, True)
    links = parse_links("t\n1\t1000\t1\n1\t1\t2\t0.5\t10\t0\t1.5\t0.1\n")
    assert links[0].length_m == 500.0
