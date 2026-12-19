#!/usr/bin/env python3
"""Stand-in for the NeTrainSim binary in interactive mode (-I), for tests.

Same protocol: one JSON command per stdin line ({"target_frac": f} or
{"coast": true}), one "NTS_JSON {...}" state line per simulated second. The train
accelerates towards target x limit with a fixed limit and ends at the route length
(the sum of the link lengths in the -l file). Like NeTrainSim, it also prints lines
that are not states.
"""

import json
import sys

LIMIT_MPS = 20.0


def route_length(argv: list[str]) -> float:
    links = argv[argv.index("-l") + 1]
    with open(links) as f:
        rows = [line.split() for line in f.read().splitlines()[2:] if line.strip()]
    return sum(float(r[3]) for r in rows)


def main() -> None:
    length = route_length(sys.argv)
    position = speed = consumed = regenerated = 0.0
    for t, line in enumerate(sys.stdin, start=1):
        command = json.loads(line)
        previous = speed
        if command.get("coast"):
            speed = max(0.0, speed - 0.05)
        else:
            target = command["target_frac"] * LIMIT_MPS
            if speed < target:
                speed = min(target, speed + 0.6)
                consumed += 0.3 * (speed / LIMIT_MPS + 0.1)
            else:
                speed = max(target, speed - 0.8)
                regenerated += 0.05
        position = min(length, position + speed)
        state = {
            "time_s": t,
            "position_m": position,
            "speed_mps": speed,
            "acceleration_mps2": speed - previous,
            "speed_limit_mps": LIMIT_MPS,
            "energy_consumed_kwh_cum": consumed,
            "energy_regenerated_kwh_cum": regenerated,
            "notch": int(speed / LIMIT_MPS * 8),
            "notch_max": 8,
            "terminated": position >= length,
        }
        # NeTrainSim also prints progress lines: the client must skip them
        print(f"step {t} done")
        print("NTS_JSON " + json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
