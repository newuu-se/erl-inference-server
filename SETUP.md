# Setting up a laptop for the live experiment (Windows 11 or macOS)

Everything runs in Docker: the NeTrainSim simulator (compiled inside the image), the
inference server with the trained policies, and the web app. You only install Git and
Docker Desktop. Plan on about 30 minutes the first time, most of it downloads.

What runs, once set up:

| | Address |
|---|---|
| Web app (Live page) | http://localhost:8080 |
| Inference server API docs | http://localhost:8000/docs |

The database of every call is written to the `data` folder inside `dockerize`.

---

## 1. Install Git and Docker Desktop

### Windows 11

1. **Check that virtualization is on.** Open Task Manager (Ctrl+Shift+Esc), go to
   *Performance* > *CPU*, and look for **Virtualization: Enabled**.
   If it says *Disabled*, restart into the BIOS/UEFI setup (usually F2, F10, F12 or Del
   at power-on) and enable **Intel VT-x / Intel Virtualization Technology** or
   **AMD SVM / AMD-V**, then save and restart.
2. **Install WSL 2** (Docker uses it to run Linux containers; you do not need to set up
   anything inside it). Open **PowerShell as Administrator** (Start, type *PowerShell*,
   right-click, *Run as administrator*) and run:
   ```powershell
   wsl --install --no-distribution
   ```
   Restart the computer when it finishes.
3. **Install Git and Docker Desktop.** In a normal PowerShell window:
   ```powershell
   winget install --id Git.Git -e
   winget install --id Docker.DockerDesktop -e
   ```
   (Or download them from https://git-scm.com/download/win and
   https://www.docker.com/products/docker-desktop/.)
   If the Docker installer asks, keep **Use WSL 2 instead of Hyper-V** ticked.
   Restart or sign out and in again if it asks.
4. **Start Docker Desktop** from the Start menu, accept the terms, and skip the sign-in
   (an account is not needed). Wait until the bottom-left corner says **Engine running**.
   If it says WSL needs updating, run `wsl --update` in PowerShell and start it again.
5. Close and reopen PowerShell so it finds `git` and `docker`, then check:
   ```powershell
   docker run --rm hello-world
   ```

### macOS (Apple Silicon or Intel)

1. **Install Git** (comes with Apple's command line tools). In Terminal:
   ```bash
   xcode-select --install
   ```
   and click *Install* in the window that opens.
2. **Install Docker Desktop**: download the build for your chip from
   https://www.docker.com/products/docker-desktop/ (*Apple Silicon* for M1/M2/M3/M4,
   *Intel chip* otherwise; Apple menu > *About This Mac* shows which), open the `.dmg`,
   and drag Docker to Applications.
   (With Homebrew: `brew install --cask docker`.)
3. **Start Docker** from Applications, accept the terms, allow it to install its helper,
   and skip the sign-in. Wait for **Engine running**.
4. Check in Terminal:
   ```bash
   docker run --rm hello-world
   ```

The images build natively for Apple Silicon (arm64); Rosetta is not needed.

### Both: give Docker enough memory

Docker Desktop > *Settings* > *Resources*: at least **4 GB memory** (6 GB is better while
building). On Windows with the WSL 2 backend this setting is managed by Windows and is
usually fine as it is.

---

## 2. Get the code

Put both repositories side by side in one folder, for example `Documents\train-experiment`
(Windows) or `~/train-experiment` (macOS). Use PowerShell on Windows, Terminal on macOS:

```bash
mkdir train-experiment
cd train-experiment
git clone -b feat/sim-inference-server https://github.com/newuu-se/erl-inference-server.git dockerize
git clone -b feat/live-api-client https://github.com/abduraufdev77/train-das.git
```

The result must look like this (the web app is found at `../train-das/web`):

```
train-experiment/
  dockerize/      inference server, Dockerfiles, docker-compose.yaml, samples/
  train-das/      web app (web/)
```

`erl-inference-server` is private: Git asks you to sign in to a GitHub account that has
access. NeTrainSim does not need to be cloned; the build downloads it from GitHub
(`newuu-se/NeTrainSim`, branch `interactive-mode-speed`).

---

## 3. Build and start

```bash
cd dockerize
docker compose up -d --build
```

The first build takes 15 to 30 minutes and downloads about 1.5 GB: it compiles the
simulator, installs PyTorch (CPU version) and builds the web app. The server image takes
about 2.4 GB of disk. Later starts take seconds.

Check that both are up:

```bash
docker compose ps
```

`api` shows **(healthy)** about a minute after it starts (loading the model).

---

## 4. Use it

1. Open **http://localhost:8080**. The badge at the top right should say *server online*.
   The *Server URL* box should read `/api`.
2. Choose the four files. For the Tashkent–Khodjikent training route they are in
   `dockerize/samples`:

   | Box | File |
   |---|---|
   | Nodes file | `samples/route/nodes.dat` |
   | Links file | `samples/route/links.dat` |
   | Trains file | `samples/route/trains_forward.dat` (or `trains_return.dat` with *Trip: return*) |
   | Node lon/lat table | `samples/nodes_lonlat.csv` |

   Each file gets a green tick, then the route is drawn on the map.
3. Press **Start session** (a few seconds).
4. Press **Test drive** to replay a train along the route, or **Device GPS** on the train.
   When the real train arrives, press **Arrived: finish RL trip** (the test drive does it
   by itself) so the model's simulated train completes the route.
5. **Download CSV** saves what the page received. Every call is also in
   `dockerize/data/inference.db` (SQLite); copy that file after the experiment.

### GPS on the train

- *Device GPS* uses the location of the laptop the page is open on. Allow location for the
  browser: Windows *Settings* > *Privacy & security* > *Location*; macOS *System Settings*
  > *Privacy & Security* > *Location Services*. Most laptops have no GPS chip and place
  themselves by Wi-Fi, which is poor on a moving train: a USB GPS receiver that Windows or
  macOS uses as its location source is far better.
- The page must be opened as `http://localhost:8080` on the laptop running Docker.
  Browsers block GPS on plain `http://` addresses other than localhost, so a phone opening
  the laptop's address cannot use its own GPS without setting up https.
- The map background is downloaded from OpenFreeMap, so it needs internet (mobile data
  is enough). The model and the simulators work offline.

---

## Everyday commands (run inside `dockerize`)

| | |
|---|---|
| Start (after a restart of the laptop) | `docker compose up -d` (Docker Desktop must be running) |
| Stop | `docker compose down` |
| Server log | `docker compose logs -f api` |
| Update to new code | `git pull` in both folders, then `docker compose up -d --build` |
| Pick up new simulator commits | `docker compose build --no-cache api`, then `docker compose up -d` |
| Web app in another folder | set `WEB_DIR=/path/to/train-das/web` in a `.env` file next to `docker-compose.yaml` |

Both containers restart by themselves when Docker Desktop starts, unless you stopped them
with `docker compose down`.

## Troubleshooting

- **`port is already allocated`**: something else uses 8000 or 8080. Stop it, or change
  the left number in `ports:` in `docker-compose.yaml` (for example `"8081:80"`) and open
  that port instead.
- **`unable to prepare context: path "../train-das/web" not found`**: the two folders are
  not side by side, or `train-das` is missing. See step 2.
- **The build stops while downloading**: run `docker compose up -d --build` again; it
  continues where it stopped.
- **Page says *server offline***: wait a minute after starting, then check
  `docker compose ps` and `docker compose logs api`.
- **Windows: Docker Desktop says virtualization or WSL is missing**: repeat steps 1 and 2
  of the Windows section.
