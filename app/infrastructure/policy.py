"""The trained policy: loading Tianshou checkpoints and running the actor."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic
from torch.distributions import Independent, Normal

from app.domain.normalizer import OBSERVATION_SIZE

HIDDEN_SIZES = [256, 128, 64]
DEVICE = torch.device("cpu")


class Policy:
    def __init__(self, actor: ContinuousActorProbabilistic, checkpoint: Path):
        self.actor = actor
        self.checkpoint = checkpoint

    @classmethod
    def load(cls, checkpoint: Path) -> Policy:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")
        state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        prefix = next(
            (p for p in ("policy.actor.", "actor.")
             if isinstance(state, dict) and p + "sigma_param" in state),
            None,
        )
        if prefix is None:
            raise ValueError(f"{checkpoint} is not a continuous-policy checkpoint")
        actor = ContinuousActorProbabilistic(
            preprocess_net=Net(state_shape=(OBSERVATION_SIZE,), hidden_sizes=HIDDEN_SIZES),
            action_shape=(1,),
            unbounded=True,
        ).to(DEVICE)
        actor.load_state_dict(
            {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)},
            strict=True,
        )
        actor.eval()
        return cls(actor, checkpoint)

    def act(self, obs: np.ndarray, stochastic: bool = False) -> tuple[float, float]:
        """(raw Gaussian output, action a in [0, 1]); a = (clip(raw, -1, 1) + 1) / 2."""
        with torch.inference_mode():
            loc_scale, _ = self.actor(torch.as_tensor(obs, device=DEVICE).unsqueeze(0))
            dist = Independent(Normal(*loc_scale), 1)
            raw = float((dist.sample() if stochastic else dist.mode).reshape(-1)[0])
        return raw, (float(np.clip(raw, -1.0, 1.0)) + 1.0) / 2.0

    def default_deadline_s(self) -> int | None:
        """deadline_s from the run_config.json next to the checkpoint, if there is one."""
        cfg = self.checkpoint.parent / "run_config.json"
        return json.loads(cfg.read_text()).get("deadline_s") if cfg.is_file() else None


class PolicyStore:
    """Loads each checkpoint once; all sessions of a trip share its policy."""

    def __init__(self) -> None:
        self._policies: dict[Path, Policy] = {}
        self._lock = threading.Lock()

    def get(self, checkpoint: Path) -> Policy:
        with self._lock:
            if checkpoint not in self._policies:
                self._policies[checkpoint] = Policy.load(checkpoint)
            return self._policies[checkpoint]
