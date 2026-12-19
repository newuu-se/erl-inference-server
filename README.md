# ERL inference server

FastAPI service that runs the ERL train-control policy on real-train data. Each session
shadows the real train with two NeTrainSim simulations:

- **rl**: driven by the policy's target speed,
- **driver**: driven by the real driver's speed.

Every call is logged to SQLite. The image contains:

- the NeTrainSim simulator, from a [newuu-se/uzrail-interactive-simulator](https://github.com/newuu-se/uzrail-interactive-simulator) release,
- the Tashkent–Khodjikent route, from a [newuu-se/train-routes](https://github.com/newuu-se/train-routes) release,
- the forward and return policies, from a [newuu-se/rail-energy-saving-rl-model](https://github.com/newuu-se/rail-energy-saving-rl-model) release.

The versions are pinned at the top of the [Dockerfile](Dockerfile).

## Run

**From Docker Hub**

```bash
docker run -d -p 8000:8000 -v erl-data:/app/data newuu/erl-inference-server:1.0.0
```

Tags: `1.0.0` never changes, `1.0` and `1` follow the newest matching release, `latest`
is the newest release. `/health` reports the running version.

**From this repository**

```bash
docker compose up -d --build
```

The API docs are then at http://localhost:8000/docs. The database and the simulator
output are kept in a Docker volume. To copy the database out:

```bash
docker compose cp api:/app/data/inference.db .
```

### Settings (environment variables)

| Variable | Default |
|---|---|
| `MAX_SESSIONS` | `10` sessions at once (each runs two simulators) |
| `SESSION_IDLE_TIMEOUT_S` | `1800`: stop a session after this long without a call (`0` = never) |
| `CORS_ORIGINS` | `*` (comma-separated) |
| `ROUTE_DIR` | `/opt/erl/route`: NeTrainSim nodes, links and trains files and `nodes_lonlat.csv` |
| `MODELS_DIR` | `/opt/erl/models`: `forward/` and `return/`, each with `policy.pth` and `run_config.json` |

### Publish a new image

Changes go through `develop` and reach `main` in a pull request. In that pull request,
bump [VERSION](VERSION) ([semver](https://semver.org): major for breaking API changes).
GitHub Actions then builds the image for amd64 and arm64, and fails if that version is
already on Docker Hub. Once merged, it pushes the image tagged with the version and `latest`.

## API

| Endpoint | |
|---|---|
| `POST /session` | Start a session. Form fields: `trip` (`forward` or `return`), optional `deadline_s` and `label`. Returns `session_id` and the route geometry. |
| `POST /predict` | JSON with `speed_mps`, `prev_speed_mps`, `longitude`, `latitude`, optional `time_s` and `session_id`. Returns the policy output and the state of both simulators. |
| `POST /session/finish` | After the real train arrives, let the policy drive the rl simulator to the end of the route. |
| `GET /session`, `GET /session/route`, `DELETE /session` | Inspect, get the route of, or stop a session. |
| `GET /sessions` | All running sessions with their latest state and energy history. |
| `GET /predictions` | Logged calls of a session, newest first. |

`session_id` may be left out while only one session is running.

## Tests

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest
```

The tests use a small synthetic route, a stand-in for the NeTrainSim binary
(`tests/fake_netrainsim.py`) and a stub policy, so they run on Linux or macOS without Docker,
the simulator or the trained model. They also run on GitHub Actions for every pull request.

## Code layout

Layered: each layer depends only on the ones below it.

```
app/
  main.py            app factory: wiring, CORS, lifespan
  config.py          settings from environment variables
  api/               HTTP endpoints, request/response schemas, error → status mapping
  services/          session use cases: start, predict, finish, stop, idle reaper
  domain/            route model, observation normalizer, GPS track, control rules (no I/O)
  infrastructure/    NeTrainSim processes, SQLite, policy checkpoints, route files
tests/               pytest, mirroring app/: domain/, infrastructure/, api/
```
