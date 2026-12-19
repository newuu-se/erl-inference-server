"""The train's route: NeTrainSim node/link/train file parsing and the path model.

Lookups mirror what the simulator reports in interactive mode
(NeTrainSim/src/NeTrainSimConsole/main.cpp, simulator.cpp).
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

LOOKAHEAD_DISTANCES = (500.0, 1000.0, 2000.0)  # m, same as the simulator


# ── File parsing ────────────────────────────────────────────────────────────
def _data_rows(text: str) -> tuple[list[str], list[list[str]]]:
    """(scale line, data rows) of a NeTrainSim .dat file: line 1 is a title,
    line 2 holds the count and scales, the rest are records."""
    lines = [line.split() for line in text.splitlines()[1:] if line.strip()]
    if not lines:
        raise ValueError("file has no data")
    return lines[0], lines[1:]


@dataclass
class Node:
    id: int
    x: float
    y: float
    is_terminal: bool


@dataclass
class Link:
    id: int
    from_node: int
    to_node: int
    length_m: float
    speed_limit_mps: float
    grade_perc: float
    curvature: float


def parse_nodes(text: str) -> dict[int, Node]:
    head, rows = _data_rows(text)
    x_scale = float(head[1]) if len(head) > 1 else 1.0
    y_scale = float(head[2]) if len(head) > 2 else 1.0
    nodes = {}
    for r in rows:
        node = Node(
            id=int(r[0]),
            x=float(r[1]) * x_scale,
            y=float(r[2]) * y_scale,
            is_terminal=bool(int(float(r[3]))) if len(r) > 3 else False,
        )
        nodes[node.id] = node
    if not nodes:
        raise ValueError("nodes file has no nodes")
    return nodes


def parse_links(text: str) -> list[Link]:
    head, rows = _data_rows(text)
    length_scale = float(head[1]) if len(head) > 1 else 1.0
    speed_scale = float(head[2]) if len(head) > 2 else 1.0
    links = [
        Link(
            id=int(r[0]),
            from_node=int(r[1]),
            to_node=int(r[2]),
            length_m=float(r[3]) * length_scale,
            speed_limit_mps=float(r[4]) * speed_scale,
            grade_perc=float(r[6]),
            curvature=float(r[7]),
        )
        for r in rows
    ]
    if not links:
        raise ValueError("links file has no links")
    return links


@dataclass
class TrainSpec:
    path: list[int]
    length_m: float
    # distance (m) of each vehicle's centre behind the train's tip, locomotives first
    centroids_m: list[float]


def parse_train(text: str) -> TrainSpec:
    """The first train of a trains file: its path (node ids) and its length."""
    rows = [line.split() for line in text.splitlines()[2:] if line.strip()]
    if not rows:
        raise ValueError("trains file has no trains")
    r = rows[0]
    path = [int(n) for n in r[1].split(",")]
    vehicle_lengths = []
    # locomotives: count, power, eff, axles, drag, area, LENGTH, weight, type
    for loco in r[4].split(";"):
        f = loco.split(",")
        vehicle_lengths += [float(f[6])] * int(float(f[0]))
    # cars: count, axles, drag, area, LENGTH, gross, tare, type
    if len(r) > 5:
        for car in r[5].split(";"):
            f = car.split(",")
            vehicle_lengths += [float(f[4])] * int(float(f[0]))
    centroids, front = [], 0.0
    for length in vehicle_lengths:
        centroids.append(front + length / 2)
        front += length
    return TrainSpec(path=path, length_m=front, centroids_m=centroids)


# ── Route ───────────────────────────────────────────────────────────────────
@dataclass
class Route:
    """The train's path through the network, with everything the observation needs."""

    nodes: dict[int, Node]
    links: list[Link]
    train: TrainSpec
    # filled by __post_init__
    path_nodes: list[int] = field(init=False)
    path_links: list[Link] = field(init=False)
    path_grades: np.ndarray = field(init=False)  # grade in the direction of travel
    cum: np.ndarray = field(init=False)  # distance (m) of each path node from the start
    length_m: float = field(init=False)
    max_speed_limit_mps: float = field(init=False)
    max_abs_grade_perc: float = field(init=False)

    def __post_init__(self):
        self._build_path()
        # normalization scales come from the whole links file, as in training
        self.max_speed_limit_mps = max(link.speed_limit_mps for link in self.links)
        self.max_abs_grade_perc = max(1e-8, *(abs(link.grade_perc) for link in self.links))
        self._limits = np.array([link.speed_limit_mps for link in self.path_links])
        self._curv = np.array([link.curvature for link in self.path_links])
        terminal_idx = [
            i for i, n in enumerate(self.path_nodes) if i > 0 and self.nodes[n].is_terminal
        ]
        last = len(self.path_nodes) - 1
        if last not in terminal_idx:
            terminal_idx.append(last)
        self._stops_m = np.array(sorted(self.cum[i] for i in terminal_idx))

    def _build_path(self):
        """Shortest path through every node the trains file lists, as NeTrainSim
        routes a train (links are traversable both ways)."""
        adjacency: dict[int, list[tuple[int, Link]]] = {}
        for link in self.links:
            adjacency.setdefault(link.from_node, []).append((link.to_node, link))
            adjacency.setdefault(link.to_node, []).append((link.from_node, link))
        waypoints = self.train.path
        for n in waypoints:
            if n not in adjacency:
                raise ValueError(f"train path node {n} is not on any link")
        nodes = [waypoints[0]]
        links: list[Link] = []
        for a, b in pairwise(waypoints):
            seg_nodes, seg_links = _shortest_path(adjacency, a, b)
            nodes += seg_nodes[1:]
            links += seg_links
        if not links:
            raise ValueError("train path has no links")
        self.path_nodes = nodes
        self.path_links = links
        self.path_grades = np.array(
            [
                link.grade_perc if link.from_node == nodes[i] else -link.grade_perc
                for i, link in enumerate(links)
            ]
        )
        self.cum = np.concatenate([[0.0], np.cumsum([link.length_m for link in links])])
        self.length_m = float(self.cum[-1])

    # ── lookups ───────────────────────────────────────────────────────────
    def link_index(self, distance_m: float) -> int:
        d = min(max(distance_m, 0.0), self.length_m)
        return min(max(bisect_right(self.cum, d) - 1, 0), len(self.path_links) - 1)

    def speed_limit(self, distance_m: float) -> float:
        """The limit the simulator applies (Simulator::playTrainOneTimeStep): the
        lowest of the tip's link and the links under every vehicle's centre."""
        idx = [self.link_index(distance_m)] + [
            self.link_index(distance_m - c) for c in self.train.centroids_m
        ]
        return float(self._limits[idx].min())

    def lookahead(self, distance_m: float) -> tuple[list[float], list[float]]:
        """Mean grade and lowest limit over the next 0.5/1/2 km. If the path ends
        inside a window its lowest limit is 0 (the train stops there)."""
        start = min(max(distance_m, 0.0), self.length_m)
        first = self.link_index(start)
        grades, limits = [], []
        for h in LOOKAHEAD_DISTANCES:
            end = start + h
            last = self.link_index(min(end, self.length_m))
            lo = np.maximum(self.cum[first : last + 1], start)
            hi = np.minimum(self.cum[first + 1 : last + 2], end)
            overlap = np.maximum(hi - lo, 0.0)
            covered = overlap.sum()
            used = overlap > 0
            mean_grade = (
                float((self.path_grades[first : last + 1] * overlap).sum() / covered)
                if covered > 0 else 0.0
            )
            min_limit = float(self._limits[first : last + 1][used].min()) if used.any() else 0.0
            if covered < h - 1e-6:
                min_limit = 0.0
            grades.append(mean_grade)
            limits.append(min_limit)
        return grades, limits

    def next_stop(self, distance_m: float, link_distance_m: float | None = None) -> float:
        """Distance to the next station (terminal node) or the end of the path. The
        station is the first one after link_distance_m (default distance_m)."""
        ref = distance_m if link_distance_m is None else link_distance_m
        i = bisect_right(self._stops_m, ref)
        stop = self._stops_m[i] if i < len(self._stops_m) else self.length_m
        return float(max(0.0, stop - distance_m))

    def features(self, distance_m: float, link_distance_m: float | None = None) -> dict:
        """Raw route features. Look-ahead windows start at distance_m (the tip).
        Grade, curvature, speed limit and which station is next are read at
        link_distance_m (default distance_m): see Normalizer.observation."""
        ref = distance_m if link_distance_m is None else link_distance_m
        i = self.link_index(ref)
        grades_ahead, limits_ahead = self.lookahead(distance_m)
        return {
            "link_id": self.path_links[i].id,
            "grade_perc": float(self.path_grades[i]),
            "curvature_perc": float(self._curv[i]),
            "link_max_speed_mps": float(self._limits[i]),
            "speed_limit_mps": self.speed_limit(ref),
            "grade_ahead_perc": grades_ahead,
            "speed_limit_min_ahead_mps": limits_ahead,
            "next_stop_m": self.next_stop(distance_m, ref),
        }


def _shortest_path(adjacency, start: int, goal: int) -> tuple[list[int], list[Link]]:
    best = {start: 0.0}
    prev: dict[int, tuple[int, Link]] = {}
    heap = [(0.0, start)]
    while heap:
        d, n = heapq.heappop(heap)
        if n == goal:
            break
        if d > best.get(n, math.inf):
            continue
        for m, link in adjacency.get(n, []):
            nd = d + link.length_m
            if nd < best.get(m, math.inf):
                best[m] = nd
                prev[m] = (n, link)
                heapq.heappush(heap, (nd, m))
    if goal not in best:
        raise ValueError(f"no path from node {start} to node {goal}")
    nodes, links = [goal], []
    while nodes[-1] != start:
        n, link = prev[nodes[-1]]
        nodes.append(n)
        links.append(link)
    return nodes[::-1], links[::-1]
