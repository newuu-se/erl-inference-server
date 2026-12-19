# UzRail Driver Advisory API

An HTTP API that suggests energy-saving target speeds to a train driver in real time. The train app sends the train's GPS position and speed; the API answers with the speed the trained reinforcement learning (RL) model recommends, and with the energy the trip would use when driven by the model next to the energy the real driver is using.

> [!NOTE]
> The API serves one route for now: Tashkent (Южный вокзал) – Khodjikent, 74.9 km, in both directions. The model is trained in [newuu-se/uzrail-energy-saving-rl-model](https://github.com/newuu-se/uzrail-energy-saving-rl-model).

## How it works

A trip is a **session**. Each session runs two copies of the [UzRail Interactive Simulator](https://github.com/newuu-se/uzrail-interactive-simulator) alongside the real train:

- **rl** follows the model: every call, the model sets a target speed as a share of the speed limit, or coasting.
- **driver** follows the real driver: every call, it is set to the real train's speed.

Both start together and are advanced to the real train's time, so their energy use can be compared at any point of the trip. When the real train arrives, the rl simulator finishes the route on its own. Every call is logged to SQLite.

The image contains everything the API needs, each from a pinned release (versions at the top of the [Dockerfile](Dockerfile)):

| What | From |
|---|---|
| Train simulator (console build, amd64 and arm64) | [newuu-se/uzrail-interactive-simulator](https://github.com/newuu-se/uzrail-interactive-simulator/releases) |
| Route: network files and GPS coordinates of the nodes | [newuu-se/uzrail-route-data](https://github.com/newuu-se/uzrail-route-data/releases) |
| Trained model: forward and return policies | [newuu-se/uzrail-energy-saving-rl-model](https://github.com/newuu-se/uzrail-energy-saving-rl-model/releases) |

## Running

### From Docker Hub

```shell
docker run -d -p 8000:8000 -v advisory-data:/app/data qobiljon/uzrail-driver-advisory-api:1.0.0
```

The tag `1.0.0` never changes; `1.0` and `1` follow the newest matching release, and `latest` is the newest release. `GET /health` reports the running version.

### From this repository

```shell
docker compose up -d --build
```

The interactive API docs are at http://localhost:8000/docs. The database and the simulator output are kept in the Docker volume. To copy the database out:

```shell
docker compose cp api:/app/data/inference.db .
```

### Settings

Environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `MAX_SESSIONS` | `10` | Sessions at once; each runs two simulators |
| `SESSION_IDLE_TIMEOUT_S` | `1800` | Stop a session after this many seconds without a call (`0` = never) |
| `CORS_ORIGINS` | `*` | Allowed browser origins, comma-separated |
| `NETRAINSIM_BIN` | `/opt/netrainsim/bin/NeTrainSim` | The simulator's console binary |
| `ROUTE_DIR` | `/opt/uzrail/route` | Route files: `nodes.dat`, `links.dat`, `trains_forward.dat`, `trains_return.dat`, `nodes_lonlat.csv` |
| `MODELS_DIR` | `/opt/uzrail/models` | `forward/` and `return/`, each with `policy.pth` and `run_config.json` |

## API

A typical trip:

1. `POST /session` with `trip` (`forward` or `return`) starts the session and returns its `session_id` and the route geometry.
2. `POST /predict` as the train moves, with its speed, GPS position and `session_id`.
3. `POST /session/finish` when the train arrives.

| Endpoint | |
|---|---|
| `POST /session` | Start a session. Form fields: `trip`, optional `deadline_s` (default from the model) and `label` (for example the train number). |
| `POST /predict` | JSON with `speed_mps`, `prev_speed_mps`, `longitude`, `latitude`, `session_id` and optional `time_s` (seconds since departure). Returns the recommended target (`rl.output`), the state and energy of both simulators, and the GPS fix snapped onto the track. |
| `POST /session/finish` | Let the rl simulator drive to the end of the route; returns whether it arrived and its energy. |
| `GET /session`, `GET /session/route`, `DELETE /session` | Inspect a session, get its route, or stop it. |
| `GET /sessions` | All running sessions with their latest state and energy history. |
| `GET /predictions` | Logged calls of a session, newest first. |
| `GET /health` | Status, version and running sessions. |

`session_id` may be left out while only one session is running. The full request and response fields are in the API docs at `/docs`.

## Development

### Tests and checks

```shell
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
ruff check .          # lint (add --fix to fix what it can)
ruff format .         # format
mypy                  # type check app/
pytest --cov          # tests, with coverage (CI fails below 95 %)
```

The checks are set in [pyproject.toml](pyproject.toml), and every pull request runs them, the same as the tests.

The tests use a small synthetic route, a stand-in for the simulator ([tests/fake_netrainsim.py](tests/fake_netrainsim.py)) and a stub model, so they run on Linux or macOS without Docker, the simulator or the trained model.

### Code layout

Each layer depends only on the ones below it.

```
app/
  main.py            app factory: wiring, CORS, startup and shutdown
  config.py          settings from environment variables
  api/               HTTP endpoints, request and response schemas, errors → status codes
  services/          session use cases: start, predict, finish, stop, idle timeout
  domain/            route model, observation normalizer, GPS track, control rules (no I/O)
  infrastructure/    simulator processes, SQLite (Peewee models), model checkpoints, route files
tests/               pytest, mirroring app/
```

### Contributing

1. Branch off `develop` and open a pull request into `develop`. The checks and tests must pass before merging.
2. To release, open a pull request from `develop` into `main`, and bump [VERSION](VERSION) in it ([semver](https://semver.org): major for breaking API changes). The image is built for amd64 and arm64; the check fails if that version is already on Docker Hub.
3. Each merge into `main` pushes `qobiljon/uzrail-driver-advisory-api` to Docker Hub, tagged with the version and `latest`.
