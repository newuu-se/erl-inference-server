# Inference server + NeTrainSim, in one image.
# Builds natively on Intel/AMD (amd64) and Apple Silicon / ARM (arm64).

# ── 1. Compile the simulator ────────────────────────────────────────────────
FROM ubuntu:24.04 AS simulator
ARG NETRAINSIM_REPO=https://github.com/newuu-se/NeTrainSim.git
# branch with interactive mode (-I), speed targets and next-stop distance.
# A branch name, tag or commit. Docker caches this step: after new commits on the branch,
# rebuild with  docker compose build --no-cache api  (or pass a commit here).
ARG NETRAINSIM_REF=interactive-mode-speed
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake make g++ qt6-base-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git init -q NeTrainSim && cd NeTrainSim \
    && git remote add origin "$NETRAINSIM_REPO" \
    && git fetch -q --depth 1 origin "$NETRAINSIM_REF" \
    && git checkout -q FETCH_HEAD
RUN cd NeTrainSim \
    && cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_GUI=OFF -DBUILD_SERVER=OFF -DBUILD_INSTALLER=OFF \
    && cmake --build build --target NeTrainSimConsole -j"$(nproc)" \
    && mkdir -p /opt/netrainsim \
    && cp build/src/NeTrainSimConsole/NeTrainSim build/src/NeTrainSim/libNeTrainSimCore.so /opt/netrainsim/

# ── 2. Server ───────────────────────────────────────────────────────────────
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv libqt6core6t64 libqt6xml6t64 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
# CPU-only PyTorch: far smaller than the default CUDA build; has amd64 and arm64 wheels
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --from=simulator /opt/netrainsim /opt/netrainsim
# fail the build here if the simulator cannot find its libraries
RUN ! LD_LIBRARY_PATH=/opt/netrainsim ldd /opt/netrainsim/NeTrainSim | grep "not found"

COPY app app
COPY checkpoints/policy_best.pth checkpoints/run_config.json checkpoints/
COPY checkpoints/return/policy_best.pth checkpoints/return/run_config.json checkpoints/return/
COPY samples samples

ENV NETRAINSIM_BIN=/opt/netrainsim/NeTrainSim \
    DATABASE_PATH=/app/data/inference.db \
    SESSIONS_DIR=/app/data/sessions
VOLUME /app/data
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
