"""One NeTrainSim process in interactive mode (-I): one JSON command in, one state out.

Same protocol as in training (rl/train_env.py in uzrail-energy-saving-rl-model):
write {"target_frac": f} or {"coast": true} on stdin, the simulator runs one second
and prints "NTS_JSON {...}" on stdout.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path
from typing import IO

STATE_PREFIX = "NTS_JSON "
READ_TIMEOUT_S = 30.0


class SimulatorError(RuntimeError):
    pass


class Simulator:
    def __init__(self, binary: str, nodes: Path, links: Path, trains: Path, workdir: Path, name: str):
        self.name = name
        out_dir = workdir / f"sim_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._stderr_path = workdir / f"sim_{name}.stderr.log"
        # open for the life of the process; closed in close()
        self._stderr = open(self._stderr_path, "w")  # noqa: SIM115
        command = [binary, "-n", str(nodes), "-l", str(links), "-t", str(trains), "-p", "1.0", "-o", str(out_dir), "-I"]
        self._proc: subprocess.Popen[str] | None = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            bufsize=1,
            cwd=workdir,
        )
        self._out: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._drain, args=(self._proc.stdout,), daemon=True).start()
        self.state: dict | None = None
        self.consumed_cum_kwh = 0.0
        self.last_step_energy_kwh = 0.0
        self.regen_cum_kwh = 0.0
        self.last_step_regen_kwh = 0.0
        self.last_command: dict | None = None

    def _drain(self, stdout: IO[str] | None) -> None:
        try:
            for line in stdout or ():
                self._out.put(line)
        except (ValueError, OSError):
            pass
        self._out.put(None)

    @property
    def finished(self) -> bool:
        return bool(self.state and self.state.get("terminated"))

    def send(self, command: dict) -> None:
        self.last_command = command
        stdin = self._proc.stdin if self._proc else None
        if stdin is None:
            raise SimulatorError(f"{self.name} simulator is closed")
        try:
            stdin.write(json.dumps(command) + "\n")
            stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise SimulatorError(f"{self.name} simulator is not running ({exc})") from exc

    def receive(self) -> dict:
        while True:
            try:
                line = self._out.get(timeout=READ_TIMEOUT_S)
            except queue.Empty:
                raise SimulatorError(f"{self.name} simulator gave no output for {READ_TIMEOUT_S:.0f} s") from None
            if line is None:
                raise SimulatorError(
                    f"{self.name} simulator exited (code {self._proc.poll() if self._proc else None}); "
                    f"see {self._stderr_path}"
                )
            if line.startswith(STATE_PREFIX):
                state = json.loads(line[len(STATE_PREFIX) :])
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

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=5)  # lets it write its summary file
        except (subprocess.TimeoutExpired, OSError):
            pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()  # the drain thread has seen its end: the process exited
            self._stderr.close()


def step_together(sims: list[Simulator], commands: list) -> None:
    """Advance several simulators one second each: all commands are written before
    any state is read, so the processes compute their steps in parallel. A command
    may be a callable that gets the simulator and returns the command."""
    commands = [c(s) if callable(c) else c for s, c in zip(sims, commands, strict=True)]
    active = [(s, c) for s, c in zip(sims, commands, strict=True) if not s.finished]
    for sim, command in active:
        sim.send(command)
    for sim, _ in active:
        sim.receive()


def full_speed_positions(
    binary: str, nodes: Path, links: Path, trains: Path, workdir: Path, max_steps: int
) -> list[float]:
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
