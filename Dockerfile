# syntax=docker/dockerfile:1
# ERL inference server: the NeTrainSim simulator, the trained policies, the route
# data and the API in one image. Builds natively for linux/amd64 and linux/arm64.
#
#   docker build -t newuu/erl-inference-server .
#   docker run -d -p 8000:8000 -v erl-data:/app/data newuu/erl-inference-server

# ── Versions ────────────────────────────────────────────────────────────────
# NeTrainSim: a commit (or tag) of newuu-se/NeTrainSim with interactive mode (-I).
# This one is the head of the interactive-mode-speed branch on 2026-12-14.
ARG NETRAINSIM_REF=1ff5da8124cbfc637b602871204e584c7f3342da
# Route data: release of newuu-se/train-routes.
ARG DATA_VERSION=v1.0.0
ARG DATA_SHA256=<ROUTE_SHA256>
# Policies: release of newuu-se/ERL.
ARG MODELS_VERSION=policy-v1.0.0
ARG MODELS_SHA256=<POLICIES_SHA256>

# ── 1. Simulator ────────────────────────────────────────────────────────────
# Same Debian release as the runtime image, so the Qt libraries it links against match.
FROM debian:bookworm-20261218-slim AS simulator
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ make qt6-base-dev \
    && rm -rf /var/lib/apt/lists/*
ARG NETRAINSIM_REF
# The source archive, not the git repo: the repo has a submodule entry without a URL,
# which a git checkout fails on and the console build does not need.
ADD https://github.com/newuu-se/NeTrainSim/archive/${NETRAINSIM_REF}.tar.gz /tmp/netrainsim.tar.gz
RUN mkdir /src && tar -xzf /tmp/netrainsim.tar.gz -C /src --strip-components=1 \
    && cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_GUI=OFF -DBUILD_SERVER=OFF -DBUILD_INSTALLER=OFF \
    && cmake --build /build --target NeTrainSimConsole -j"$(nproc)" \
    # the server points LD_LIBRARY_PATH at the binary's folder, so the core library goes next to it
    && mkdir /out && cp /build/src/NeTrainSimConsole/NeTrainSim /build/src/NeTrainSim/libNeTrainSimCore.so /out/

# ── 2. Route data and policies ──────────────────────────────────────────────
FROM debian:bookworm-20261218-slim AS assets
ARG DATA_VERSION DATA_SHA256 MODELS_VERSION MODELS_SHA256
ADD --checksum=sha256:${DATA_SHA256} \
    https://github.com/newuu-se/train-routes/releases/download/${DATA_VERSION}/tash-khodji.tar.gz /tmp/
ADD --checksum=sha256:${MODELS_SHA256} \
    https://github.com/newuu-se/ERL/releases/download/${MODELS_VERSION}/erl-policies.tar.gz /tmp/
RUN mkdir /out && tar -xzf /tmp/tash-khodji.tar.gz -C /out && tar -xzf /tmp/erl-policies.tar.gz -C /out

# ── 3. Runtime ──────────────────────────────────────────────────────────────
FROM python:3.12.16-slim-bookworm
# Qt runtime libraries the simulator links against
RUN apt-get update && apt-get install -y --no-install-recommends libqt6core6 libqt6xml6 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=simulator /out /opt/netrainsim
COPY --from=assets /out/tash-khodji /opt/erl/route
COPY --from=assets /out/policies /opt/erl/models
COPY app app

# The database and session files go to /app/data. Create it owned by the app user,
# so a named volume mounted there starts with the same owner.
RUN useradd --system app && mkdir data && chown app data
USER app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
