"""One NeTrainSim process in interactive mode (-I): one JSON command in, one state out.

Same protocol as erl/rl/train_env.py: write {"target_frac": f} or {"coast": true}
on stdin, the simulator runs one second and prints "NTS_JSON {...}" on stdout.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from pathlib import Path

STATE_PREFIX = "NTS_JSON "
READ_TIMEOUT_S = 30.0


class SimulatorError(RuntimeError):
    pass


class Simulator:
    def __init__(self, binary: str, nodes: Path, links: Path, trains: Path,
                 workdir: Path, name: str):
        self.name = name
        out_dir = workdir / f"sim_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._stderr_path = workdir / f"sim_{name}.stderr.log"
        self._stderr = open(self._stderr_path, "w")
        env = os.environ.copy()
        # The build embeds an absolute rpath from the machine it was built on;
        # libNeTrainSimCore.so sits next to the binary, so point the loader there.
        bin_dir = str(Path(binary).resolve().parent)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (bin_dir, str(Path(bin_dir).parent / "NeTrainSim"),
                        env.get("LD_LIBRARY_PATH", "")) if p
        )
        command = [binary, "-n", str(nodes), "-l", str(links), "-t", str(trains),
                   "-p", "1.0", "-o", str(out_dir), "-I"]
        self._proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._stderr, text=True, bufsize=1, env=env, cwd=workdir,
        )
        self._out: queue.Queue = queue.Queue()
        threading.Thread(target=self._drain, daemon=True).start()
        self.state: dict | None = None
        self.consumed_cum_kwh = 0.0
        self.last_step_energy_kwh = 0.0
        self.regen_cum_kwh = 0.0
        self.last_step_regen_kwh = 0.0
        self.last_command: dict | None = None

    def _drain(self):
        try:
            for line in self._proc.stdout:
                self._out.put(line)
        except (ValueError, OSError):
            pass
        self._out.put(None)

    @property
    def finished(self) -> bool:
        return bool(self.state and self.state.get("terminated"))

    def send(self, command: dict) -> None:
        self.last_command = command
        try:
            self._proc.stdin.write(json.dumps(command) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise SimulatorError(f"{self.name} simulator is not running ({exc})") from exc

    def receive(self) -> dict:
        while True:
            try:
                line = self._out.get(timeout=READ_TIMEOUT_S)
            except queue.Empty:
                raise SimulatorError(
                    f"{self.name} simulator gave no output for {READ_TIMEOUT_S:.0f} s"
                ) from None
            if line is None:
                raise SimulatorError(
                    f"{self.name} simulator exited (code {self._proc.poll()}); "
                    f"see {self._stderr_path}"
                )
            if line.startswith(STATE_PREFIX):
                state = json.loads(line[len(STATE_PREFIX):])
                consumed = float(state["energy_consumed_kwh_cum"])
                self.last_step_energy_kwh = consumed - self.consumed_cum_kwh
                self.consumed_cum_kwh = consumed
                regen = float(state["energy_regenerated_kwh_cum"])
                self.last_step_regen_kwh = regen - self.regen_cum_kwh
                self.regen_cum_kwh = regen
                self.state = state
                return state

    def step(self, command: dict) -> dict:
        self.send(command)
        return self.receive()

    def close(self):
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            self._proc.wait(timeout=5)  # lets it write its summary file
        except (subprocess.TimeoutExpired, OSError):
            pass
        finally:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5)
            self._proc = None
            self._stderr.close()


def floor_command(sim: Simulator, target: float, band_mps: float) -> dict:
    """train_env.NeTrainSimEnv._command under "floor" semantics, from the
    simulator's own last state: hold target x limit, but coast when the simulated
    train is faster than that (+ band) or braked in the last second."""
    if target <= 0.0:
        return {"coast": True}
    st = sim.state or {}
    faster = float(st.get("speed_mps", 0.0)) > target * float(st.get("speed_limit_mps", 0.0)) + band_mps
    braked = (
        sim.last_command is not None and "coast" not in sim.last_command
        and sim.last_step_regen_kwh > 1e-9 and sim.last_step_energy_kwh <= 1e-9
    )
    return {"coast": True} if faster or braked else {"target_frac": round(target, 6)}


def step_together(sims: list[Simulator], commands: list) -> None:
    """Advance several simulators one second each: all commands are written before
    any state is read, so the processes compute their steps in parallel. A command
    may be a callable that gets the simulator and returns the command."""
    commands = [c(s) if callable(c) else c for s, c in zip(sims, commands)]
    active = [(s, c) for s, c in zip(sims, commands) if not s.finished]
    for sim, command in active:
        sim.send(command)
    for sim, _ in active:
        sim.receive()


def full_speed_positions(binary: str, nodes: Path, links: Path, trains: Path,
                         workdir: Path, max_steps: int) -> list[float]:
    """Positions (m) after each second of the full-speed trip, driven exactly like
    train_env._pace_schedule: one coast second, then 100 % of the limit."""
    sim = Simulator(binary, nodes, links, trains, workdir, "pace")
    try:
        state = sim.step({"coast": True})
        positions = [0.0, float(state["position_m"])]
        while not state["terminated"]:
            if len(positions) > max_steps:
                raise SimulatorError(f"full-speed trip did not arrive in {max_steps} s")
            state = sim.step({"target_frac": 1.0})
            positions.append(float(state["position_m"]))
        return positions
    finally:
        sim.close()
