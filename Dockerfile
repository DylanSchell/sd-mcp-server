# Build stage — BuildKit cache mounts keep the cargo registry and target dir
# across rebuilds, so incremental builds are fast and no placeholder source is
# needed. The platform is injected by buildx (defaults to the host arch if
# building directly).
FROM rust:1.100-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the full source tree, then build. Dependency and incremental caches are
# preserved via the cache mounts below.
COPY . .

# The registry cache is shared across the concurrent multi-platform builds
# (amd64 + arm64). `sharing=locked` serializes access so they don't race
# unpacking the same crate (e.g. `File exists` on .cargo-ok).
RUN --mount=type=cache,sharing=locked,target=/usr/local/cargo/registry \
    cargo build --release

# Runtime stage — a minimal image for the NAS. `rust:*-slim` builds against a
# newer glibc than bookworm, so use trixie (GLIBC 2.41) to match.
FROM debian:trixie-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=build /app/target/release/sd-mcp-server /usr/local/bin/sd-mcp-server

# Config and output volumes.
ENV SD_MCP_CONFIG=/data/config.yaml
VOLUME ["/data"]

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD wget -qO- http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["sd-mcp-server"]
