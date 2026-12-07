from bisect import bisect_right
from dataclasses import dataclass
from typing import Literal
import numpy as np


def read_links_file(path: str) -> list[dict[str, float | int]]:
    """Read the links file and return link data."""
    lines = []
    with open(path) as f:
        lines = [
            i.strip().split() for i in f.readlines()[2:] if i.strip()
        ]  # Skip the first two header lines

    return [
        {
            "link_id": int(line[0]),
            "from_node": int(line[1]),
            "to_node": int(line[2]),
            "length_m": float(line[3]),
            "speed_limit_mps": float(line[4]),
            "grade": float(line[6]),
            "curvature": float(line[7]),
        }
        for line in lines
    ]


@dataclass
class NormalizationConfig:
    speed_scale: float
    grade_scale: float
    curvature_scale: float
    energy_scale: float
    acceleration_scale: float

    @classmethod
    def from_links(
        cls,
        links: list[dict],
        energy_scale: float,
        acceleration_scale: float,
    ):
        return cls(
            speed_scale=max(
                max(x["speed_limit_mps"] for x in links),
                1e-8,
            ),
            grade_scale=max(
                max(abs(x["grade"]) for x in links),
                1e-8,
            ),
            curvature_scale=max(
                max(abs(x["curvature"]) for x in links),
                1e-8,
            ),
            energy_scale=energy_scale,
            acceleration_scale=acceleration_scale,
        )


class RailwayProfile:
    """
    Loads railway links and provides raw and normalized track properties.

    Each link represents a track segment with constant:
        - speed limit
        - grade
        - curvature

    Supports lookup by distance or estimated travel time.
    """

    def __init__(
        self,
        links: list[dict],
        config: NormalizationConfig | None = None,
    ):
        self.config = config or NormalizationConfig()

        self.links = sorted(links, key=lambda x: x["link_id"])

        if not self.links:
            raise ValueError("No railway links provided.")

        self._prepare_links()

    @classmethod
    def from_file(
        cls,
        path: str,
        config: NormalizationConfig | None = None,
    ) -> RailwayProfile:
        links = read_links_file(path)
        return cls(links, config)

    def _prepare_links(self):
        """Calculate cumulative distance/time and normalized properties."""

        self.starts = []
        self.ends = []
        self.cumulative_times = []

        distance = 0.0
        travel_time = 0.0

        for link in self.links:
            length = float(link["length_m"])
            speed = float(link["speed_limit_mps"])

            if length <= 0:
                raise ValueError(f"Invalid link length: {length}")

            if speed <= 0:
                raise ValueError(f"Invalid speed limit: {speed}")

            self.starts.append(distance)
            self.ends.append(distance + length)

            # Nominal travel time at the link speed limit.
            travel_time += length / speed
            self.cumulative_times.append(travel_time)

            link["start_m"] = distance
            link["end_m"] = distance + length
            link["start_time_s"] = travel_time - length / speed
            link["end_time_s"] = travel_time

            distance += length

        self.total_distance = distance
        self.total_time = travel_time

        self.starts = np.asarray(self.starts)
        self.ends = np.asarray(self.ends)
        self.cumulative_times = np.asarray(self.cumulative_times)

        self._normalize_links()

    def _normalize_links(self):
        """Add normalized fields without modifying raw physical values."""

        c = self.config

        for link in self.links:
            link["speed_limit_norm"] = np.clip(
                link["speed_limit_mps"] / c.speed_scale, 0, 2
            )

            link["grade_norm"] = np.clip(
                link["grade"] / c.grade_scale, -1, 1
            )

            link["curvature_norm"] = np.clip(
                link["curvature"] / c.curvature_scale, -1, 1
            )

    # ---------------------------------------------------------
    # Link lookup
    # ---------------------------------------------------------

    def link_at_distance(self, distance_m: float) -> dict:
        """Return the link containing the specified route distance."""

        d = np.clip(distance_m, 0, self.total_distance)

        idx = bisect_right(self.starts, d) - 1
        idx = max(0, min(idx, len(self.links) - 1))

        return self.links[idx]

    def link_at_time(self, time_s: float) -> dict:
        """
        Return the nominal link at elapsed time.

        Time is estimated assuming travel at each link's speed limit.
        """

        t = np.clip(time_s, 0, self.total_time)

        idx = bisect_right(self.cumulative_times, t)
        idx = min(idx, len(self.links) - 1)

        return self.links[idx]

    def distance_at_time(self, time_s: float) -> float:
        """Convert nominal elapsed time to route distance."""

        t = np.clip(time_s, 0, self.total_time)

        idx = min(
            bisect_right(self.cumulative_times, t),
            len(self.links) - 1,
        )

        link = self.links[idx]

        local_time = t - link["start_time_s"]

        distance = (
            link["start_m"]
            + local_time * link["speed_limit_mps"]
        )

        return min(distance, link["end_m"])

    def time_at_distance(self, distance_m: float) -> float:
        """Convert route distance to nominal elapsed time."""

        link = self.link_at_distance(distance_m)

        local_distance = np.clip(
            distance_m - link["start_m"],
            0,
            link["length_m"],
        )

        return (
            link["start_time_s"]
            + local_distance / link["speed_limit_mps"]
        )

    # ---------------------------------------------------------
    # Properties at current position
    # ---------------------------------------------------------

    def properties_at_distance(self, distance_m: float) -> dict:
        """Get raw and normalized properties at a route distance."""

        link = self.link_at_distance(distance_m)

        return {
            "link_id": link["link_id"],
            "speed_limit": link["speed_limit_mps"],
            "speed_limit_norm": link["speed_limit_norm"],
            "grade": link["grade"],
            "grade_norm": link["grade_norm"],
            "curvature": link["curvature"],
            "curvature_norm": link["curvature_norm"],
        }

    def properties_at_time(self, time_s: float) -> dict:
        distance = self.distance_at_time(time_s)
        return self.properties_at_distance(distance)

    # ---------------------------------------------------------
    # Lookahead properties
    # ---------------------------------------------------------

    def lookahead(
        self,
        distance_m: float,
        lookahead_m: float,
    ) -> dict:
        """
        Calculate mean grade and minimum speed limit over
        the specified distance ahead.

        Partial links are handled correctly.
        """

        start = np.clip(distance_m, 0, self.total_distance)
        end = min(start + lookahead_m, self.total_distance)

        if end <= start:
            link = self.link_at_distance(start)
            return {
                "mean_grade": link["grade"],
                "mean_grade_norm": link["grade_norm"],
                "min_speed_limit": link["speed_limit_mps"],
                "min_speed_limit_norm": link["speed_limit_norm"],
            }

        weighted_grade = 0.0
        total_length = 0.0
        min_speed = float("inf")

        for link in self.links:
            overlap_start = max(start, link["start_m"])
            overlap_end = min(end, link["end_m"])

            overlap = overlap_end - overlap_start

            if overlap <= 0:
                continue

            weighted_grade += link["grade"] * overlap
            total_length += overlap

            min_speed = min(
                min_speed,
                link["speed_limit_mps"],
            )

        mean_grade = weighted_grade / total_length

        return {
            "mean_grade": mean_grade,
            "mean_grade_norm": np.clip(
                mean_grade / self.config.grade_scale, -1, 1
            ),
            "min_speed_limit": min_speed,
            "min_speed_limit_norm": np.clip(
                min_speed / self.config.speed_scale, 0, 2
            ),
        }

    def lookahead_features(self, distance_m: float) -> list[float]:
        """Return the six lookahead features in observation order."""

        horizons = [500, 1000, 2000]

        results = [
            self.lookahead(distance_m, h)
            for h in horizons
        ]

        return (
            [r["mean_grade_norm"] for r in results]
            + [r["min_speed_limit_norm"] for r in results]
        )
