# ERL inference server

FastAPI service that runs the continuous-target policy trained by `erl/rl/train.py`
on real-train data and shadows it with two NeTrainSim simulations:

- **rl**: driven by the policy's target (fraction of the speed limit),
- **driver**: driven by the real driver's speed divided by the current speed limit.

Every `/predict` call is logged to SQLite with the policy output and both simulator states.

**To run it on a laptop for the experiment (Windows or macOS), follow [SETUP.md](SETUP.md):**
Docker builds the simulator, the server and the web app, and `docker compose up -d --build`
starts them.

The rest of this file is for development. NeTrainSim only runs on Linux, so on Windows
develop inside WSL.

## Run (WSL)

```bash
cd /mnt/d/projects/nuu/china-trains/dockerize
cp .env.example .env            # only if .env does not exist yet
.linux-venv/bin/pip install -r requirements.txt     # or: uv pip install --python .linux-venv/bin/python -r requirements.txt
.linux-venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000
```

Interactive API docs: http://localhost:8000/docs (WSL forwards localhost to Windows).

Settings (`.env` or environment; relative paths are from `dockerize/`):

| Variable | Default |
|---|---|
| `MODEL_CHECKPOINT_PATH` | `checkpoints/policy_best.pth` (forward trip) |
| `MODEL_CHECKPOINT_PATH_RETURN` | `checkpoints/return/policy_best.pth` |
| `NETRAINSIM_BIN` | `../NeTrainSim/build-linux/src/NeTrainSimConsole/NeTrainSim` |
| `DATABASE_PATH` | `data/inference.db` |
| `SESSIONS_DIR` | `sessions` (uploaded files and simulator output, one folder per session) |
| `CORS_ORIGINS` | `*` (comma-separated origins allowed to call the API from a browser) |
| `MAX_SESSIONS` | `10` (sessions running at once; each runs two simulators) |
| `SESSION_IDLE_TIMEOUT_S` | `1800` (stop a session after this long without a call; `0` = never) |

The simulator build carries an absolute library path from the machine it was built on;
the server sets `LD_LIBRARY_PATH` to the binary's folder, where `libNeTrainSimCore.so` is.

## API

### `POST /session`

| Field | |
|---|---|
| `trip` | `forward` (default) or `return`: picks the checkpoint and its deadline |
| `deadline_s` | optional; default `deadline_s` from the checkpoint's `run_config.json` (forward 7680, return 7560) |
| `label` | optional name shown on the Sessions dashboard, e.g. the train number |

Builds the normalizer from the built-in files in `samples/route/` and
`samples/nodes_lonlat.csv`, measures the pace schedule (one full-speed
simulator trip, as in training, about 3 s) and starts both simulators with `-I`.
The response includes `session_id` and `route`, the same geometry as `POST /route`.

**Several sessions run at the same time**, one per train: each has its own normalizer,
pace schedule and its own two simulator processes, and starting one leaves the others
running. Pass `session_id` to `/predict`, `/session/finish`, `GET /session`,
`GET /session/route`, `DELETE /session` and `/predictions`. It may be left out only while
exactly one session runs (otherwise 400). A session that gets no call for
`SESSION_IDLE_TIMEOUT_S` (default 30 min) is stopped; at most `MAX_SESSIONS` (default 10)
run at once (429 beyond that). Each session costs two NeTrainSim processes.

### `GET /sessions`

Every running session, oldest first, for the dashboard: `label`, `trip`, `last_seen_s`,
`current` (latest real speed, `recommended_speed_mps` = policy output × limit or `null`
with `coast: true`, limit, distance, snapped `lonlat`; `null` before the first
`/predict`), `rl` and `driver` (position, speed, `energy_kwh` consumed so far, `lonlat`,
`arrived`) and `energy_history` (`{"rl": [[t, kWh], ...], "driver": [...]}`, downsampled to
about `?points=300` points each).

#### The lon/lat file (`geo_file`)

- CSV/TSV with a header naming `lon` (or `lng`, `longitude`) and `lat` (`latitude`), and
  optionally `node_id`; headerless rows are read as `lon,lat` or `node_id,lon,lat`.
  A GeoJSON `LineString` (bare, Feature or FeatureCollection) also works.
- Rows with a node id that lies on the train's path pin that node to its route distance;
  points between are interpolated. Without ids the whole line is scaled to the route
  length (and reversed if it runs against the path).
- Segment lengths may differ from the links file, but the line's total length, measured
  on the WGS84 ellipsoid, must be within **50 m** of the route length, otherwise 400.
- `tools/nodes_to_lonlat.py` converts a UTM nodes file into this table;
  `samples/nodes_lonlat.csv` is the one for the training route (+30 m against the links file).

### `POST /route` (multipart form)

The same four files; checks them and returns the geometry without starting anything,
so a client can draw the route as soon as the files are chosen:
`route_length_m`, `geo_length_m`, `length_difference_m`, `mapping`, `line`
(`[{distance_m, lon, lat}]`), `stations` (`[{node_id, distance_m, lonlat}]`) and
`profile` (`[{start_m, end_m, speed_limit_mps, grade_perc}]`). `GET /session/route`
returns it for the running session.

```bash
curl -F trip=forward http://localhost:8000/session
```

### `POST /predict` (JSON)

```json
{"speed_mps": 12.4, "prev_speed_mps": 12.1, "longitude": 69.2299, "latitude": 41.2603, "time_s": 420}
```

| Field | |
|---|---|
| `speed_mps`, `prev_speed_mps` | current and previous real speed |
| `dt_s` | seconds between the two speeds (default 1); acceleration = difference / `dt_s` |
| `longitude`, `latitude` | current GPS position (WGS84 degrees) |
| `time_s` | seconds since departure; default: wall-clock time since `POST /session` |
| `session_id` | the session from `POST /session`; may be left out only while one session runs |
| `stochastic` | sample the policy instead of taking its mean (default false) |

What happens:

1. The GPS fix is projected onto the lon/lat line (searching near the last position
   first) and mapped to the distance along the route; `gps_offset_m` is how far the fix
   is from the line.
2. The 19 features are built and normalized exactly like `NeTrainSimEnv._state_to_obs`
   (table below). Step energy and notch come from the **rl** simulator, because the real
   train reports neither.
3. The policy gives `a` in [0, 1]. `a < 0.1` means coast (as in training).
4. Commands:
   - **rl** simulator: `{"target_frac": a}`, or `{"coast": true}` whenever the rl
     simulator's own train is faster than `a × limit` (+0.01 m/s), checked every simulated
     second: the "floor" rule the policy was trained with.
   - **driver** simulator: always `{"target_frac": min(speed / limit, 1)}`, never coast
     (0.001 at standstill, because the simulator rejects 0). The response's
     `driver.ratio` is the unclipped ratio (can exceed 1).
5. Both simulators are stepped together, one second at a time, until their clock reaches
   `time_s`. The response returns both states, the features and the commands, plus
   `lonlat` for the snapped real position and `rl.lonlat`, `driver.lonlat` for where each
   simulated train is.

Each simulator output also has `steps`: every second simulated by this call
(`t`, `position_m`, `speed_mps`, `energy_kwh` consumed so far, `lon`, `lat`, `command` as
the target fraction or `null` for coast). A client that concatenates them has the full
path of both simulated trains, however far apart its calls are.

### `POST /session/finish`

The RL simulator follows trip time, and the policy is paced for the deadline, so when
the real train arrives early the RL train is still on the way. This call (made by the
browser client when its test drive arrives, or by its "finish RL trip" button) lets the
policy drive its own simulator to the end of the route: one decision per simulated
second on the RL simulator's own state, with the same floor rule, as in training. It
stops on arrival or at 2 × deadline and returns `arrived`, `sim_time_s` and `rl.steps`.
The driver simulator is not advanced. It is logged as a `predictions` row with
`source = 'rl_finish'`.

`GET /predictions?session_id=...&limit=100` returns the logged calls of a session (running or
stopped), newest first.

### Features

| # | Feature | Normalized value |
|---|---|---|
| 0 | speed | `speed / (max_route_limit / 0.95)` |
| 1 | position | `distance / route_length` |
| 2 | grade | `grade / max_abs_route_grade` (sign follows the direction of travel) |
| 3 | curvature | unchanged |
| 4 | step energy | rl simulator's last-second consumption `/ 1.5` |
| 5 | speed limit | `limit / 22.22` (lowest under the train, as the simulator applies it) |
| 6 | elapsed time | `min(time_s / deadline, 2)` |
| 7 | pace lag | `max(0, schedule(time_s) - distance) / route_length` |
| 8 | acceleration | `/ 2` |
| 9 | notch | rl simulator's `notch / max(1, notch_max)` |
| 10-12 | grade ahead 0.5/1/2 km | mean grade `/ max_abs_route_grade` |
| 13-15 | limit ahead 0.5/1/2 km | lowest limit `/ 22.22` (0 if the route ends inside the window) |
| 16 | next stop | `min(distance to next station or route end, 10 km) / 10 km` |
| 17-18 | previous target, coast flag | unchanged |

NeTrainSim reads the tip's link before it moves the train each second, so its reported
grade, curvature, limit and next station describe where the train was one second earlier.
The normalizer reads those features at `distance - speed × 1 s` to match what the policy
saw in training (`REPORT_LAG_S` in `route.py`).

### Database

`data/inference.db` (SQLite): `sessions` (one row per `POST /session`) and `predictions`
(inputs, distance, the 19 features, raw and final policy output, both commands, both
simulator states, and every simulated second of the call in `rl_sim_steps` and
`driver_sim_steps`, all as JSON; `source` is `gps` or `rl_finish`). Older databases get
the new columns added on start.

## Tests (WSL)

```bash
R=../train-routes/tash-khodji/netrainsim_v2
# the normalizer against erl/rl/train_env.py on a full simulated trip
.linux-venv/bin/python tests/check_normalizer.py --nodes ../data/nodesFile_24_stations.dat \
    --links $R/linksFile_v2_fixed_speed.dat --trains $R/trainsFile_rl.dat
# end to end against a running server: replays a simulated trip as the "real" train
.linux-venv/bin/python tests/replay.py --nodes ../data/nodesFile_24_stations.dat \
    --links $R/linksFile_v2_fixed_speed.dat --trains $R/trainsFile_rl.dat --geo samples/nodes_lonlat.csv
```

## Test scenarios (for reviewers)

`scenarios/` holds ready-to-run checks. Run them from WSL / Linux in `dockerize/`:

```bash
bash scenarios/run_all.sh        # starts a server on :8000 if none is running, runs all, stops it
bash scenarios/03_full_trip_forward.sh   # or one at a time, against a running server
```

| Script | What it checks |
|---|---|
| `01_start_session.sh` | upload route files; prints route length, deadline, scales, first sim states |
| `02_single_predict.sh` | one `/predict` at the first node, 30 s in: features, policy output, both sim states |
| `03_full_trip_forward.sh` | replays a whole simulated trip (~1,370 calls); all logged, driver sim never coasts |
| `04_return_trip.sh` | return-trip checkpoint and deadline, 300 calls |
| `05_overspeed_driver.sh` | real speed 1.2 × limit: driver ratio > 1, driver command clipped to 1.0, never coast |
| `06_normalizer_check.sh` | no server: the normalizer against `erl/rl/train_env.py` on a full trip |
| `07_errors.sh` | 400 bad file, 409 no session / wrong session, 422 bad input |
| `08_inspect_db.sh` | sessions in the database and the last predictions with both sim states |

Route files default to the china-trains layout (`../data`, `../train-routes/...`).
Override with `NODES`, `LINKS`, `TRAINS`, `TRAINS_RETURN`, `URL` or `PYTHON`, e.g.
`URL=http://127.0.0.1:9000 bash scenarios/07_errors.sh`. Scenario 6 also needs the
`erl/` checkout next to `dockerize/`.

## Browser client

`train-das/web` (branch `feat/live-api-client`) has a **Live** page for this API: pick the four
files (checked in the browser, then drawn as soon as `POST /route` accepts them), start a
session, and feed positions from the device GPS or from a built-in test drive along the
route. Every `/predict` response drives the map (real train, rl sim, driver sim), the
speed and energy charts and the response log. Give each train a name there; several
browsers (trains) can run sessions at once.

The **Sessions** page (`#/sessiyalar`) polls `GET /sessions` every 2 s and shows every
connected train: current vs recommended speed, RL vs real (driver sim) energy with a
chart over trip time, and one map with all trains' current positions.
`tests/multi_session.py URL N SECONDS --keep` starts N sessions at once and drives them
concurrently, a quick way to fill the page.

### Run the server and the web app together (WSL)

1. Make sure `train-das` sits next to `dockerize` and is on the `feat/live-api-client` branch:
   ```bash
   cd /mnt/d/projects/nuu/china-trains/train-das && git checkout feat/live-api-client
   ```
2. Start both with one command:
   ```bash
   cd /mnt/d/projects/nuu/china-trains/dockerize
   bash run_live.sh
   ```
   The first run downloads the web app's libraries (about a minute). The server then takes
   about a minute to load the model. Wait for `Ready.`
   If Node.js is missing, the script prints the one-line command that installs it.
3. Open **http://localhost:5174** in your Windows browser. The page opens on the Live tab.
4. Check that the badge in the top right says *server online*. If not, the "Server URL"
   box should read `http://localhost:8000`.
5. Choose the four files. For the training route:
   - Nodes: `data/nodesFile_24_stations.dat`
   - Links: `train-routes/tash-khodji/netrainsim_v2/linksFile_v2_fixed_speed.dat`
   - Trains: `train-routes/tash-khodji/netrainsim_v2/trainsFile_rl.dat`
   - Lon/lat table: `dockerize/samples/nodes_lonlat.csv`

   Each gets a green tick, then the route appears on the map.
6. Press **Start session** (a few seconds), then **Test drive** to replay a train along the
   route (10x time by default), or **Device GPS** on a phone or laptop with GPS.
7. Press **Ctrl+C** in the WSL terminal to stop both. Logs are in `dockerize/logs/`.

Device GPS only works on `localhost` or over https, so for a phone on the train you need
to serve the page over https; the test drive needs neither.
