# ERL inference server

This standalone FastAPI project serves the continuous actor trained by `rl/train.py`.
It loads the actor weights from `MODEL_CHECKPOINT_PATH` and does not start or require
the NeTrainSim simulator.

## Run locally

From the repository root, copy `.env.example` if needed and install/run the service:

```bash
cp dockerize/.env.example dockerize/.env
python -m venv dockerize/.venv
dockerize/.venv/bin/pip install -r dockerize/requirements.txt
dockerize/.venv/bin/uvicorn main:app --app-dir dockerize --host 0.0.0.0 --port 8000
```

The supplied `.env` points to `checkpoints/policy_best.pth`. Set
`MODEL_CHECKPOINT_PATH` to another checkpoint as needed. Relative paths are resolved
from the `dockerize/` directory.

## Run with Docker

Build from the repository root:

```bash
docker build -t erl-inference ./dockerize
docker run --rm -p 8000:8000 \
  -e MODEL_CHECKPOINT_PATH=/models/policy_best.pth \
  -v "$PWD/checkpoints:/models:ro" \
  erl-inference
```

## Inference endpoint

`POST /predict` accepts one normalized 19-value observation in the same order and
scaling as `NeTrainSimEnv._state_to_obs`, plus an optional `stochastic` flag:

```json
{
  "observation": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "stochastic": false
}
```

The response includes the unscaled Gaussian `raw_action`, the policy's clipped and
scaled `target_fraction` in `[0, 1]`, and the effective simulator action. Values below
`0.1` map to coasting, matching `rl/train_env.py`. With `stochastic: false` (default),
the endpoint returns the Gaussian mode, matching deterministic evaluation.
