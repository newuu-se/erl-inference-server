"""FastAPI inference service for ERL continuous-policy checkpoints."""

import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic
from torch.distributions import Independent, Normal


PROJECT_DIR = Path(__file__).resolve().parent
OBSERVATION_SIZE = 19
HIDDEN_SIZES = [256, 128, 64]
COAST_BELOW = 0.1
DEVICE = torch.device("cpu")

load_dotenv(PROJECT_DIR / ".env")


Observation = tuple[
    Annotated[
        float,
        Field(description="Index 0: Current train speed, normalized by the speed scale."),
    ],
    Annotated[
        float,
        Field(description="Index 1: Train position as a fraction of the full route length (0 at start, 1 at end)."),
    ],
    Annotated[
        float,
        Field(description="Index 2: Current track grade, normalized by the grade scale; uphill is positive."),
    ],
    Annotated[float, Field(description="Index 3: Current track curvature value.")],
    Annotated[
        float,
        Field(description="Index 4: Energy consumed in the last simulator step, normalized by the energy scale."),
    ],
    Annotated[
        float,
        Field(description="Index 5: Current speed limit, normalized by the speed scale."),
    ],
    Annotated[
        float,
        Field(description="Index 6: Elapsed time as a fraction of the trip deadline, capped at 2."),
    ],
    Annotated[
        float,
        Field(description="Index 7: Fraction of the route behind the pace schedule; zero means on or ahead of pace."),
    ],
    Annotated[
        float,
        Field(description="Index 8: Current acceleration, normalized by the acceleration scale."),
    ],
    Annotated[
        float,
        Field(description="Index 9: Simulator-selected locomotive notch divided by the maximum notch (0 to 1)."),
    ],
    Annotated[
        float,
        Field(description="Index 10: Mean track grade over the next 0.5 km, normalized by the grade scale."),
    ],
    Annotated[
        float,
        Field(description="Index 11: Mean track grade over the next 1 km, normalized by the grade scale."),
    ],
    Annotated[
        float,
        Field(description="Index 12: Mean track grade over the next 2 km, normalized by the grade scale."),
    ],
    Annotated[
        float,
        Field(description="Index 13: Lowest speed limit over the next 0.5 km, normalized by the speed scale."),
    ],
    Annotated[
        float,
        Field(description="Index 14: Lowest speed limit over the next 1 km, normalized by the speed scale."),
    ],
    Annotated[
        float,
        Field(description="Index 15: Lowest speed limit over the next 2 km, normalized by the speed scale."),
    ],
    Annotated[
        float,
        Field(description="Index 16: Distance to the next station or trip end, divided by 10 km and capped at 1."),
    ],
    Annotated[
        float,
        Field(description="Index 17: Previous effective target as a fraction of the speed limit; zero means coast or no prior action."),
    ],
    Annotated[
        float,
        Field(description="Index 18: Previous action coast flag: 1 for coast, otherwise 0; before the first action it is 0."),
    ],
]


class PredictionRequest(BaseModel):
    observation: Observation = Field(
        description=(
            "The 19 normalized observations in index order. Each array position "
            "has an individual description."
        )
    )
    stochastic: bool = False

    @field_validator("observation")
    @classmethod
    def observation_values_must_be_finite(
        cls, values: Observation
    ) -> Observation:
        if not all(math.isfinite(value) for value in values):
            raise ValueError("observation values must all be finite")
        return values


class PredictionResponse(BaseModel):
    raw_action: float
    target_fraction: float
    effective_target: float
    coasting: bool
    command: dict[str, bool | float]


def build_actor() -> ContinuousActorProbabilistic:
    preprocess_net = Net(state_shape=(OBSERVATION_SIZE,), hidden_sizes=HIDDEN_SIZES)
    return ContinuousActorProbabilistic(
        preprocess_net=preprocess_net,
        action_shape=(1,),
        unbounded=True,
    ).to(DEVICE)


def load_actor() -> ContinuousActorProbabilistic:
    checkpoint_setting = os.environ.get("MODEL_CHECKPOINT_PATH", "").strip()
    if not checkpoint_setting:
        raise RuntimeError(
            "MODEL_CHECKPOINT_PATH must be set in dockerize/.env or the environment"
        )

    checkpoint_path = Path(checkpoint_setting).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_DIR / checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"{checkpoint_path} is not a continuous-policy checkpoint produced by this ERL trainer"
        )

    prefix = next(
        (
            candidate
            for candidate in ("policy.actor.", "actor.")
            if candidate + "sigma_param" in checkpoint
        ),
        None,
    )
    if prefix is None:
        raise ValueError(
            f"{checkpoint_path} is not a continuous-policy checkpoint produced by this ERL trainer"
        )
    actor_state = {
        key.removeprefix(prefix): value
        for key, value in checkpoint.items()
        if key.startswith(prefix)
    }
    actor = build_actor()
    actor.load_state_dict(actor_state, strict=True)
    actor.eval()
    return actor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.actor = load_actor()
    yield


app = FastAPI(
    title="ERL Inference API",
    description="Continuous-policy inference for the ERL train-control model.",
    lifespan=lifespan,
)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    actor: ContinuousActorProbabilistic = request.app.state.actor
    observation = torch.as_tensor(
        np.asarray(payload.observation, dtype=np.float32), device=DEVICE
    ).unsqueeze(0)

    with torch.inference_mode():
        loc_scale, _ = actor(observation)
        distribution = Independent(Normal(*loc_scale), 1)
        raw_tensor = distribution.sample() if payload.stochastic else distribution.mode
        raw_action = float(raw_tensor.reshape(-1)[0].item())

    target_fraction = (float(np.clip(raw_action, -1.0, 1.0)) + 1.0) / 2.0
    coasting = target_fraction < COAST_BELOW
    effective_target = 0.0 if coasting else target_fraction
    command: dict[str, bool | float] = (
        {"coast": True}
        if coasting
        else {"target_frac": effective_target}
    )
    return PredictionResponse(
        raw_action=raw_action,
        target_fraction=target_fraction,
        effective_target=effective_target,
        coasting=coasting,
        command=command,
    )
