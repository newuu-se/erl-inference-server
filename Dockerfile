# syntax=docker/dockerfile:1
# UzRail driver advisory API: the NeTrainSim simulator, the trained policies, the route
# data and the API in one image, for linux/amd64 and linux/arm64.
#
#   docker build -t qobiljon/uzrail-driver-advisory-api .
#   docker run -d -p 8000:8000 -v advisory-data:/app/data qobiljon/uzrail-driver-advisory-api

# ── Versions ────────────────────────────────────────────────────────────────
# NeTrainSim console build: release of newuu-se/uzrail-interactive-simulator.
# The checksum is of its SHA256SUMS file, which covers the archive of every architecture.
ARG NETRAINSIM_VERSION=v0.1.4-build.1
ARG NETRAINSIM_SUMS_SHA256=fb3209faf680dbf1c871f9ea85b261c74eea9cdd38c99a1b3b6d79bfdad15fcb
# Route data: release of newuu-se/uzrail-route-data.
ARG DATA_VERSION=v1.0.0
ARG DATA_SHA256=1376bb21880c5348fadb4d264810efa07f2cddd6c61fb1f4da3c683460476ab6
# Policies: release of newuu-se/uzrail-energy-saving-rl-model.
ARG MODELS_VERSION=policy-v1.0.0
ARG MODELS_SHA256=167439757c8e6630a7ae735d0d3d7d7781395a4e2343570134f090d8ad6577c2

# ── 1. Release assets ───────────────────────────────────────────────────────
FROM debian:trixie-20261218-slim AS assets
ARG NETRAINSIM_VERSION NETRAINSIM_SUMS_SHA256 DATA_VERSION DATA_SHA256 MODELS_VERSION MODELS_SHA256
# Set by the builder to the platform being built: amd64 or arm64
ARG TARGETARCH
WORKDIR /tmp/assets
ADD --checksum=sha256:${NETRAINSIM_SUMS_SHA256} \
    https://github.com/newuu-se/uzrail-interactive-simulator/releases/download/${NETRAINSIM_VERSION}/SHA256SUMS .
ADD https://github.com/newuu-se/uzrail-interactive-simulator/releases/download/${NETRAINSIM_VERSION}/netrainsim-linux-${TARGETARCH}.tar.gz .
ADD --checksum=sha256:${DATA_SHA256} \
    https://github.com/newuu-se/uzrail-route-data/releases/download/${DATA_VERSION}/tash-khodji.tar.gz .
ADD --checksum=sha256:${MODELS_SHA256} \
    https://github.com/newuu-se/uzrail-energy-saving-rl-model/releases/download/${MODELS_VERSION}/erl-policies.tar.gz .
# The simulator archive has no pinned checksum of its own: check it against the pinned SHA256SUMS
RUN sha256sum --check --ignore-missing SHA256SUMS \
    && mkdir /out && for f in *.tar.gz; do tar -xzf "$f" -C /out; done

# ── 2. Runtime ──────────────────────────────────────────────────────────────
# Debian 13, the release the simulator is built for
FROM python:3.12.16-slim-trixie
# Qt runtime libraries the simulator links against
RUN apt-get update && apt-get install -y --no-install-recommends libqt6core6t64 libqt6xml6 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# bin/NeTrainSim finds lib/libNeTrainSimCore.so on its own (rpath $ORIGIN/../lib)
COPY --from=assets /out/netrainsim/bin /opt/netrainsim/bin
COPY --from=assets /out/netrainsim/lib /opt/netrainsim/lib
COPY --from=assets /out/tash-khodji /opt/uzrail/route
COPY --from=assets /out/policies /opt/uzrail/models
COPY VERSION .
COPY app app

# The database and session files go to /app/data. Create it owned by the app user,
# so a named volume mounted there starts with the same owner.
RUN useradd --system app && mkdir data && chown app data
USER app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
